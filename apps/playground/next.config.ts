import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  turbopack: { rules: { "*.wasm": { type: "asset" } } },
  images: { unoptimized: true },
};

// A cross-origin isolated page can run the local model on multiple CPU threads.
// Static exports use the host's headers (public/_headers or vercel.json).
if (process.env.NODE_ENV === "development") {
  nextConfig.headers = async () => [{
    source: "/:path*",
    headers: [
      { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
      { key: "Cross-Origin-Embedder-Policy", value: "require-corp" },
    ],
  }];
} else {
  nextConfig.output = "export";
}

export default nextConfig;
