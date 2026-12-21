import { CircleAlert, X } from "lucide-react";
import type { AirlockApiError } from "@/lib/api-client";
import { Button, Disclosure } from "./Controls";

type Context = "approval" | "session" | "pdf" | "rules";

function explain(error: AirlockApiError, context: Context) {
  if (error.code === "LOCAL_MODEL_ERROR") return ["Local AI couldn’t finish", error.message];
  if (error.code.startsWith("LLM_UPSTREAM")) return ["The AI provider couldn’t complete the request", "Check your key and model name, or switch to Simulation."];
  switch (error.status) {
    case 0: return ["Can’t reach AgentAirlock", "Make sure the server is running, then try again."];
    case 401: return ["Session unavailable", "Start a new session from Settings and try again."];
    case 403: return ["Reviewer access required", "Check the reviewer token for this server."];
    case 409: return context === "approval"
      ? ["This request has already been reviewed", "Check the latest decision in the activity history."]
      : ["Duplicate request stopped", "A change with this request ID already exists. Use a new ID for a separate test."];
    case 410: return context === "approval"
      ? ["The original session expired", "The private details are no longer available. Run the request again to submit a new change."]
      : ["Your session expired", "Start a new session from Settings and try again."];
    case 413: return ["Request too large", "Use a smaller file or less text. PDFs can have up to 25 pages and 10 MB, with pages up to 2,400 points per side."];
    case 422:
      if (context === "pdf") return ["This PDF can’t be checked safely", "Choose a text PDF without a password, scanned pages or embedded scripts."];
      if (context === "rules") return ["Check your rules", error.message];
      return ["Check the request", "Check the action, its details and any amounts, then try again."];
    case 429: return ["Too many requests", "Wait a moment before trying again."];
    case 503: return ["The server is busy", "Wait a moment and try again."];
    default: return ["The check couldn’t finish", "Try again or open the details below to find the cause."];
  }
}

export function ErrorBanner({error, onDismiss, context = "session"}: {
  error: AirlockApiError | null; onDismiss?: () => void; context?: Context;
}) {
  if (!error) return null;
  const [title, hint] = explain(error, context);
  return <div role="alert" className="notice bad">
    <CircleAlert/><div className="grow">
      <strong>{title}</strong><p>{hint}</p>
      <Disclosure label="Technical details" title="Show the server message and request reference">
        <code>{error.status || ""} {error.code}</code>
        {error.message !== hint && <p>{error.message}</p>}
        {error.traceparent && <code>{error.traceparent}</code>}
      </Disclosure>
    </div>
    {onDismiss && <Button className="icon" title="Dismiss this message" aria-label="Dismiss" onClick={onDismiss}><X/></Button>}
  </div>;
}
