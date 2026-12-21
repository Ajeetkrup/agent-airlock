import { Suspense } from "react";
import { ConsoleShell } from "@/components/ConsoleShell";

export default function PlaygroundPage() {
  return (
    <Suspense fallback={<main role="status">Loading the playground…</main>}>
      <ConsoleShell />
    </Suspense>
  );
}
