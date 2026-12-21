import { Suspense } from "react";
import { ConsoleShell } from "@/components/ConsoleShell";

function ConsoleLoadingSkeleton() {
  return (
    <div className="min-h-screen bg-[#F8FAFC]">
      <header className="h-14 border-b border-slate-200 bg-white px-5 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="h-6 w-36 rounded bg-slate-100" />
          <div className="h-6 w-64 rounded bg-slate-100" />
        </div>
        <div className="h-6 w-48 rounded bg-slate-100" />
      </header>
      <main className="mx-auto max-w-[1440px] px-5 py-6">
        <div className="h-64 rounded-md border border-slate-200 bg-white p-6">
          <p className="text-sm text-slate-500 font-mono">
            Initializing AgentAirlock console...
          </p>
        </div>
      </main>
    </div>
  );
}

export default function PlaygroundPage() {
  return (
    <Suspense fallback={<ConsoleLoadingSkeleton />}>
      <ConsoleShell />
    </Suspense>
  );
}
