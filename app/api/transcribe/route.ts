import { del, head } from "@vercel/blob";
import { NextResponse } from "next/server";
import { denyBotTraffic } from "@/lib/bot-protection";
import {
  MAX_AUDIO_FILE_BYTES,
  isAllowedBlobPathname,
  isAllowedOrigin,
  isManagedBlobUrl,
  isValidAudioFileName,
  isValidAudioMimeType,
  normalizeTranscriptionResult,
  TRANSCRIPTION_SESSION_HEADER,
  USE_DIRECT_BLOB_URL_HANDOFF,
} from "@/lib/cloud-transcription";
import {
  assertChunkPathname,
  getTranscriptionSessionToken,
  TRANSCRIPTION_SESSION_TTL_MS,
  verifyTranscriptionSessionToken,
} from "@/lib/transcription-session";
import { checkRateLimit, peekRateLimit } from "@/lib/rate-limit";

// Long-audio chunks can take ~20-40s on Groq (fetch blob → transcribe → return).
// Default Vercel function timeout (10s hobby / 15s pro) is not enough — bump
// to 60s so individual chunk requests don't get cut off mid-flight.
export const maxDuration = 60;

const LANGUAGE_CODES: Record<string, string> = {
  english: "en",
  turkish: "tr",
  spanish: "es",
  french: "fr",
  german: "de",
  italian: "it",
  portuguese: "pt",
  russian: "ru",
  arabic: "ar",
  hindi: "hi",
  japanese: "ja",
  korean: "ko",
};

const RATE_LIMIT_WINDOW_MS = 60_000;
// Mobile long-audio transcription is chunked into many API calls.
// Keep abuse protection, but allow sustained chunk uploads.
const MAX_REQUESTS_PER_WINDOW = 90;

function jsonError(
  message: string,
  status: number,
  headers: Record<string, string> = {},
): NextResponse {
  return NextResponse.json(
    { error: message },
    {
      status,
      headers: {
        "Cache-Control": "no-store",
        ...headers,
      },
    },
  );
}

function getRequestIp(req: Request): string {
  const forwardedFor = req.headers.get("x-forwarded-for");
  if (forwardedFor) {
    return forwardedFor.split(",")[0]?.trim() || "unknown";
  }

  const realIp = req.headers.get("x-real-ip");
  if (realIp) return realIp;
  return "unknown";
}

type BlobTranscriptionRequest = { blobUrl?: string; language?: string };
type GroqRequest = {
  audioBytes: number;
  cleanupBlobUrl: string | null;
  formData: FormData;
  sessionToken: string;
};

const MAX_TRANSCRIBE_CALLS_PER_CHUNK_TOKEN = 24;

const DAY_MS = 24 * 60 * 60 * 1000;
const MB = 1024 * 1024;

function readByteBudget(envName: string, fallbackMb: number): number {
  const raw = Number(process.env[envName]);
  return Number.isFinite(raw) && raw > 0 ? Math.floor(raw * MB) : fallbackMb * MB;
}

// Every byte of audio that reaches Groq passes through Vercel's origin
// (FormData POST or a cache-MISS Blob download), so it counts toward Fast
// Origin Transfer. Cap it per IP and globally per day so a single client or a
// burst of abuse cannot exhaust the plan's transfer allowance.
// Opus at 16 kbps is ~7 MB/hour; iPhone WAV is ~115 MB/hour.
const DAILY_AUDIO_BYTES_PER_IP = readByteBudget("AUDIO_DAILY_MB_PER_IP", 150);
const DAILY_AUDIO_BYTES_GLOBAL = readByteBudget("AUDIO_DAILY_MB_GLOBAL", 300);

function buildInternalBlobStreamUrl(req: Request, pathname: string, sessionToken: string): string {
  const baseUrl = new URL(req.url);
  const streamUrl = new URL("/api/blob/file", baseUrl);
  streamUrl.searchParams.set("pathname", pathname);
  streamUrl.searchParams.set("token", sessionToken);
  return streamUrl.toString();
}

async function buildGroqFormData(req: Request): Promise<GroqRequest | NextResponse> {
  const contentType = req.headers.get("content-type") ?? "";

  if (contentType.includes("application/json")) {
    let body: BlobTranscriptionRequest;
    try {
      const parsed = (await req.json()) as unknown;
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return jsonError("Invalid JSON payload.", 400);
      }
      body = parsed as BlobTranscriptionRequest;
    } catch {
      return jsonError("Invalid JSON payload.", 400);
    }

    const blobUrl = typeof body.blobUrl === "string" ? body.blobUrl : "";
    const language = typeof body.language === "string" ? body.language : "";

    if (!isManagedBlobUrl(blobUrl)) {
      return jsonError("Invalid audio upload URL.", 400);
    }
    if (language && language !== "auto" && !LANGUAGE_CODES[language]) {
      return jsonError("Unsupported language option.", 400);
    }

    // Validate the session token against the URL path before calling Blob.
    // This avoids using the endpoint as an unauthenticated metadata oracle.
    const sessionToken = getTranscriptionSessionToken(req);
    if (!sessionToken) {
      return jsonError(`Missing or invalid ${TRANSCRIPTION_SESSION_HEADER} header.`, 401);
    }
    const requestPathname = new URL(blobUrl).pathname.replace(/^\/+/, "");
    if (!isAllowedBlobPathname(requestPathname)) {
      return jsonError("Unsupported audio upload path.", 400);
    }
    if (!assertChunkPathname(sessionToken, requestPathname)) {
      return jsonError(`Missing or invalid ${TRANSCRIPTION_SESSION_HEADER} header.`, 401);
    }

    let blobMeta;
    try {
      blobMeta = await head(blobUrl);
    } catch {
      return jsonError("Uploaded audio could not be found.", 404);
    }

    if (
      !isAllowedBlobPathname(blobMeta.pathname) ||
      !assertChunkPathname(sessionToken, blobMeta.pathname)
    ) {
      return jsonError(`Missing or invalid ${TRANSCRIPTION_SESSION_HEADER} header.`, 401);
    }
    if (blobMeta.size <= 0) {
      return jsonError("Uploaded audio file is empty.", 400);
    }
    if (blobMeta.size > MAX_AUDIO_FILE_BYTES) {
      return jsonError("Audio payload is too large.", 413);
    }
    if (!isValidAudioMimeType(blobMeta.contentType ?? "")) {
      return jsonError("Unsupported audio MIME type.", 415);
    }

    const groqFormData = new FormData();
    groqFormData.append(
      "url",
      USE_DIRECT_BLOB_URL_HANDOFF
        ? blobMeta.url
        : buildInternalBlobStreamUrl(req, blobMeta.pathname, sessionToken),
    );
    groqFormData.append("model", "whisper-large-v3");
    groqFormData.append("response_format", "verbose_json");

    if (language && language !== "auto") {
      groqFormData.append("language", LANGUAGE_CODES[language]);
    }

    return {
      audioBytes: blobMeta.size,
      cleanupBlobUrl: blobMeta.url,
      formData: groqFormData,
      sessionToken,
    };
  }

  let formData: FormData;
  try {
    formData = await req.formData();
  } catch {
    return jsonError("Invalid multipart payload.", 400);
  }
  const fileEntry = formData.get("file");
  const languageEntry = formData.get("language");

  const sessionToken = getTranscriptionSessionToken(req);
  if (!sessionToken || !verifyTranscriptionSessionToken(sessionToken)) {
    return jsonError(`Missing or invalid ${TRANSCRIPTION_SESSION_HEADER} header.`, 401);
  }

  if (!(fileEntry instanceof File)) {
    return jsonError("No audio file provided.", 400);
  }
  if (!isValidAudioFileName(fileEntry.name)) {
    return jsonError("Unsupported audio file extension.", 415);
  }
  if (fileEntry.size <= 0) {
    return jsonError("Uploaded audio file is empty.", 400);
  }
  if (fileEntry.size > MAX_AUDIO_FILE_BYTES) {
    return jsonError("Audio payload is too large.", 413);
  }
  if (!isValidAudioMimeType(fileEntry.type)) {
    return jsonError("Unsupported audio MIME type.", 415);
  }

  const language = typeof languageEntry === "string" ? languageEntry : "";
  if (language && language !== "auto" && !LANGUAGE_CODES[language]) {
    return jsonError("Unsupported language option.", 400);
  }

  const groqFormData = new FormData();
  groqFormData.append("file", fileEntry);
  groqFormData.append("model", "whisper-large-v3");
  groqFormData.append("response_format", "verbose_json");

  if (language && language !== "auto") {
    groqFormData.append("language", LANGUAGE_CODES[language]);
  }

  return { audioBytes: fileEntry.size, cleanupBlobUrl: null, formData: groqFormData, sessionToken };
}

function getDailyAudioBudgets(ip: string, audioBytes: number) {
  return [
    { identifier: ip, limit: DAILY_AUDIO_BYTES_PER_IP, namespace: "audio-bytes-ip", amount: audioBytes },
    {
      identifier: "global",
      limit: DAILY_AUDIO_BYTES_GLOBAL,
      namespace: "audio-bytes-global",
      amount: audioBytes,
    },
  ];
}

async function assertDailyAudioBudget(
  ip: string,
  audioBytes: number,
): Promise<NextResponse | null> {
  for (const budget of getDailyAudioBudgets(ip, audioBytes)) {
    // Peek only: a request that Groq rejects (429/timeout) must not consume
    // the daily allowance. The successful charges are recorded below.
    const result = await peekRateLimit({ ...budget, windowMs: DAY_MS });
    if (!result.available) {
      return jsonError("Rate limit service is temporarily unavailable.", 503, {
        "Retry-After": String(result.retryAfterSeconds),
      });
    }
    if (!result.allowed) {
      return jsonError(
        "Daily cloud transcription limit reached. Please try again later or use desktop transcription.",
        429,
        { "Retry-After": String(result.retryAfterSeconds), "X-Audio-Quota": budget.namespace },
      );
    }
  }

  return null;
}

async function recordDailyAudioUsage(ip: string, audioBytes: number): Promise<void> {
  for (const budget of getDailyAudioBudgets(ip, audioBytes)) {
    try {
      await checkRateLimit({ ...budget, windowMs: DAY_MS });
    } catch (error) {
      // The transcript is already ready; a failed accounting write must not
      // turn a successful transcription into an error.
      console.error("Daily audio budget update failed:", error);
    }
  }
}

export async function POST(req: Request) {
  try {
    if (!isAllowedOrigin(req)) {
      return jsonError("Forbidden", 403);
    }

    const botResponse = await denyBotTraffic();
    if (botResponse) return botResponse;

    const ip = getRequestIp(req);
    const rateLimit = await checkRateLimit({
      identifier: ip,
      limit: MAX_REQUESTS_PER_WINDOW,
      namespace: "transcribe",
      windowMs: RATE_LIMIT_WINDOW_MS,
    });
    if (!rateLimit.available) {
      return jsonError("Rate limit service is temporarily unavailable.", 503, {
        "Retry-After": String(rateLimit.retryAfterSeconds),
      });
    }
    if (!rateLimit.allowed) {
      return jsonError(
        "Too many requests. Please try again shortly.",
        429,
        {
          "Retry-After": String(rateLimit.retryAfterSeconds),
          "X-RateLimit-Limit": String(MAX_REQUESTS_PER_WINDOW),
          "X-RateLimit-Window": String(Math.ceil(RATE_LIMIT_WINDOW_MS / 1_000)),
          "X-RateLimit-Remaining": "0",
        },
      );
    }

    if (!process.env.GROQ_API_KEY) {
      return jsonError("GROQ_API_KEY is not configured on the server.", 500);
    }

    const groqRequest = await buildGroqFormData(req);
    if (groqRequest instanceof NextResponse) {
      return groqRequest;
    }

    // A chunk token is valid for hours; cap how often it can be replayed.
    // The cap leaves room for client retries and the Safari WAV fallback.
    const tokenUses = await checkRateLimit({
      identifier: groqRequest.sessionToken,
      limit: MAX_TRANSCRIBE_CALLS_PER_CHUNK_TOKEN,
      namespace: "chunk-token-uses",
      windowMs: TRANSCRIPTION_SESSION_TTL_MS,
    });
    const quotaResponse = !tokenUses.available
      ? jsonError("Rate limit service is temporarily unavailable.", 503, {
          "Retry-After": String(tokenUses.retryAfterSeconds),
        })
      : !tokenUses.allowed
        ? jsonError("This upload session has been used too many times. Please start again.", 429, {
            "X-Audio-Quota": "chunk-token-uses",
          })
        : await assertDailyAudioBudget(ip, groqRequest.audioBytes);
    if (quotaResponse) {
      if (groqRequest.cleanupBlobUrl) {
        await del(groqRequest.cleanupBlobUrl).catch((cleanupError) => {
          console.error("Server-side Blob cleanup failed:", cleanupError);
        });
      }
      return quotaResponse;
    }

    const response = await fetch("https://api.groq.com/openai/v1/audio/transcriptions", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${process.env.GROQ_API_KEY}`,
      },
      body: groqRequest.formData,
      signal: AbortSignal.timeout(55_000),
      cache: "no-store",
    });

    if (!response.ok) {
      // Log Groq's own message server-side; never pass it to the browser.
      const errorData = await response.json().catch(() => ({}));
      console.error("Groq rejected transcription:", response.status, errorData?.error?.message);
      const retryAfter = response.headers.get("retry-after");
      const status = response.status >= 500 ? 502 : response.status;
      const message =
        response.status === 429
          ? "Cloud transcription is busy. Please try again shortly."
          : response.status >= 500
            ? "Cloud transcription service is unavailable. Please try again."
            : "Cloud transcription could not process this audio.";
      return jsonError(message, status, retryAfter ? { "Retry-After": retryAfter } : {});
    }

    // Charge the byte budget only once Groq has accepted the audio. Charging
    // before the call made every retry consume the daily quota again.
    await recordDailyAudioUsage(ip, groqRequest.audioBytes);

    let data: unknown;
    try {
      data = await response.json();
    } finally {
      if (groqRequest.cleanupBlobUrl) {
        try {
          await del(groqRequest.cleanupBlobUrl);
        } catch (cleanupError) {
          console.error("Server-side Blob cleanup failed:", cleanupError);
        }
      }
    }

    return NextResponse.json(normalizeTranscriptionResult(data), {
      headers: { "Cache-Control": "no-store" },
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "TimeoutError") {
      return jsonError("Cloud transcription timed out. Please try again.", 504);
    }

    console.error("Groq transcription error:", error);
    return jsonError("Internal Server Error", 500);
  }
}
