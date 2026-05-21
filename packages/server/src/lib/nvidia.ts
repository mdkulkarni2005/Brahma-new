import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import type { LanguageModel } from "ai";

// NVIDIA NIM exposes an OpenAI-compatible Chat Completions API. We talk to the
// hosted catalog at build.nvidia.com through this base URL.
const NVIDIA_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1";

// NIM hosts 100+ models but only some support function/tool calling, which the
// agent needs to read files and run commands. These are known-good for tools;
// the picker tags them and sorts them first. Everything else is still
// selectable but may only work for plain chat.
export const TOOL_CAPABLE_NIM_MODELS: readonly string[] = [
  "qwen/qwen2.5-coder-32b-instruct",
  "meta/llama-3.3-70b-instruct",
  "meta/llama-3.1-405b-instruct",
  "nvidia/llama-3.3-nemotron-super-49b-v1",
  "nvidia/llama-3.1-nemotron-70b-instruct",
  "deepseek-ai/deepseek-r1",
  "mistralai/mistral-large-2-instruct",
  "mistralai/mixtral-8x22b-instruct-v0.1",
];

// Model ids returned by /v1/models that are not chat models. The picker is for
// chat, so these are dropped.
const NON_CHAT_MODEL_PATTERN = /(embed|embedding|rerank|reranking|ocr)/i;

const NVIDIA_MODELS_CACHE_TTL_MS = 5 * 60_000;

export type NvidiaModel = {
  id: string;
  toolCapable: boolean;
};

function getNvidiaApiKey(): string {
  const key = process.env.NVIDIA_NIM_API_KEY;
  if (!key) {
    throw new Error("NVIDIA_NIM_API_KEY environment variable is required");
  }
  return key;
}

let provider: ReturnType<typeof createOpenAICompatible> | null = null;

function getNvidiaProvider() {
  if (!provider) {
    provider = createOpenAICompatible({
      name: "nvidia-nim",
      baseURL: NVIDIA_NIM_BASE_URL,
      apiKey: getNvidiaApiKey(),
    });
  }
  return provider;
}

// Any model id not in the static registry is treated as a live NIM model.
export function resolveNvidiaModel(modelId: string): LanguageModel {
  return getNvidiaProvider()(modelId);
}

let modelsCache: { fetchedAt: number; models: NvidiaModel[] } | null = null;

// Fetches the live NIM catalog. Cached for a few minutes so opening the model
// picker repeatedly does not hammer NVIDIA. Concurrent calls racing the fetch
// is harmless — the last write wins.
export async function listNvidiaModels(): Promise<NvidiaModel[]> {
  if (modelsCache && Date.now() - modelsCache.fetchedAt < NVIDIA_MODELS_CACHE_TTL_MS) {
    return modelsCache.models;
  }

  const response = await fetch(`${NVIDIA_NIM_BASE_URL}/models`, {
    headers: { Authorization: `Bearer ${getNvidiaApiKey()}` },
  });

  if (!response.ok) {
    throw new Error(`NVIDIA NIM models request failed with status ${response.status}`);
  }

  const body = (await response.json()) as { data?: { id?: unknown }[] };
  const toolCapable = new Set(TOOL_CAPABLE_NIM_MODELS);

  const ids = (body.data ?? [])
    .map((entry) => entry.id)
    .filter((id): id is string => typeof id === "string" && id.length > 0)
    .filter((id) => !NON_CHAT_MODEL_PATTERN.test(id));

  const models: NvidiaModel[] = [...new Set(ids)]
    .map((id) => ({ id, toolCapable: toolCapable.has(id) }))
    .sort((a, b) => {
      // Tool-capable models first, then alphabetical within each group.
      if (a.toolCapable !== b.toolCapable) return a.toolCapable ? -1 : 1;
      return a.id.localeCompare(b.id);
    });

  // Don't cache an empty catalog — a transient empty response shouldn't
  // suppress real models for the next 5 minutes.
  if (models.length > 0) {
    modelsCache = { fetchedAt: Date.now(), models };
  }
  return models;
}
