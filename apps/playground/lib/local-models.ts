// Immutable publisher revisions. The download must match both size and SHA-256.
export const MODELS = [
  {
    id: "LFM3-1.7B-Q8_0",
    name: "LFM3 1.7B",
    repo: "LiquidAI/LFM3-1.7B-GGUF",
    revision: "cd0c74c575b5c416f3011b5b4c298077f26ca8c2",
    bytes: 1846238496,
    sha: "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6",
    ram: 4
  },
  {
    id: "qwen2.5-0.5b-instruct-q8_0",
    name: "Qwen2.5 0.5B Instruct",
    repo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    revision: "9217f5db79a29953eb74d5343926648285ec7e67",
    bytes: 675710816,
    sha: "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e",
    ram: 2
  },
  {
    id: "LFM2.5-350M-Q8_0",
    name: "LFM2.5 350M",
    repo: "LiquidAI/LFM2.5-350M-GGUF",
    revision: "657e078c94084481950a2d555a941481f715536b",
    bytes: 379217632,
    sha: "be036a757295e550098b85e13f6af2735d0fa73b41e1156a40c7d8e8e32a5766",
    ram: 1.5
  }
] as const;

export type LocalModel = (typeof MODELS)[number];
export type RunMode = "local" | "cloud" | "rules";
export type LocalChoice = { model: LocalModel["id"]; tool_name: string };

export function modelSize(bytes: number) {
  return bytes >= 1e9 ? (bytes / 1e9).toFixed(2) + " GB" : Math.round(bytes / 1e6) + " MB";
}

export function modelURL(model: LocalModel) {
  return "https://huggingface.co/" + model.repo + "/resolve/" + model.revision + "/" + model.id + ".gguf";
}

// deviceMemory is a rounded total, never a measurement of currently free RAM.
// Budget half for this tab unless the visitor explicitly sets a smaller/larger budget.
export function recommendedModel(budget: number, free: number, saved: string[]) {
  return MODELS.find(m => m.ram <= budget && (saved.includes(m.id) || hasStorage(m, free)));
}

export function hasStorage(model: LocalModel, available: number) {
  return available >= model.bytes + 64 * 1024 * 1024;
}

async function directory() {
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle("agentairlock-q8", { create: true });
}

function filename(model: LocalModel) {
  return model.sha + ".gguf";
}

export async function cachedFile(model: LocalModel) {
  try {
    const dir = await directory();
    const handle = await dir.getFileHandle(filename(model));
    const file = await handle.getFile();
    return file.size === model.bytes ? file : null;
  } catch (err) {
    if (err instanceof DOMException && err.name === "NotFoundError") return null;
    throw err;
  }
}

export async function inspectDevice() {
  const estimate = await navigator.storage.estimate();
  const reported = (navigator as Navigator & {deviceMemory?: number}).deviceMemory;
  const saved = [];
  for (const model of MODELS) if (await cachedFile(model)) saved.push(model.id);
  return {
    reported, saved,
    free: estimate.quota == null ? Infinity : estimate.quota - (estimate.usage ?? 0),
  };
}

export async function removeModel(model: LocalModel) {
  await (await directory()).removeEntry(filename(model));
}

// OPFS commits only on close. A cancellation, partial response or bad checksum
// cannot replace a previous verified file. Never build a multi-GB ArrayBuffer.
export async function downloadModel(model: LocalModel, signal: AbortSignal, progress: (bytes: number) => void) {
  const { sha256 } = await import("@noble/hashes/sha2.js");
  const { bytesToHex } = await import("@noble/hashes/utils.js");
  const response = await fetch(modelURL(model), {
    signal, credentials: "omit", cache: "no-store", referrerPolicy: "no-referrer",
  });
  if (!response.ok || !response.body) throw new Error("download");
  const dir = await directory();
  const handle = await dir.getFileHandle(filename(model), {create: true});
  const output = await handle.createWritable();
  const digest = sha256.create();
  let count = 0;
  let lastUpdate = 0;
  try {
    const reader = response.body.getReader();
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      signal.throwIfAborted();
      count += value.length;
      if (count > model.bytes) throw new Error("integrity");
      digest.update(value);
      await output.write(value);
      if (performance.now() - lastUpdate > 100) {
        progress(count);
        lastUpdate = performance.now();
      }
    }
    signal.throwIfAborted();
    if (count !== model.bytes || bytesToHex(digest.digest()) !== model.sha) throw new Error("integrity");
    await output.close();
    progress(count);
  } catch (error) {
    await output.abort().catch(() => {});
    throw error;
  }
}
