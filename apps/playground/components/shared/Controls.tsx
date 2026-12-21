import { useEffect, useId, useRef, useState, type ComponentProps, type ReactNode } from "react";
import { Check, ChevronDown, Copy, Eye, EyeOff } from "lucide-react";

type ButtonProps = ComponentProps<"button"> & { title: string };

export function Button({ title, ...props }: ButtonProps) {
  const id = useId();
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [position, setPosition] = useState<{left: number; top: number; width: number; above: boolean} | null>(null);

  function hide() {
    if (timer.current) clearTimeout(timer.current);
    setPosition(null);
  }

  function show(button: HTMLButtonElement) {
    hide();
    timer.current = setTimeout(() => {
      const rect = button.getBoundingClientRect();
      const width = Math.min(280, window.innerWidth - 24);
      const center = rect.left + rect.width / 2;
      const above = rect.top > 130;
      setPosition({
        width, above, top: above ? rect.top - 9 : rect.bottom + 9,
        left: Math.max(12, Math.min(center - width / 2, window.innerWidth - width - 12)),
      });
    }, 340);
  }

  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);
  useEffect(() => {
    if (!position) return;
    window.addEventListener("scroll", hide, true);
    window.addEventListener("resize", hide);
    return () => {
      window.removeEventListener("scroll", hide, true);
      window.removeEventListener("resize", hide);
    };
  }, [position]);

  return <>
    <button type="button" aria-describedby={id} title={position ? "" : title}
      onPointerEnter={e => { if (e.pointerType === "mouse") show(e.currentTarget); }}
      onPointerLeave={hide} onPointerDown={hide}
      onFocus={e => { if (e.currentTarget.matches(":focus-visible")) show(e.currentTarget); }}
      onBlur={hide} onKeyDown={hide} {...props}/>
    <span id={id} role="tooltip" hidden={!position} className="button-hint"
      style={position ? {top: position.top, left: position.left, width: position.width,
        transform: position.above ? "translateY(-100%)" : undefined} : undefined}>
      <span>{title}</span>
    </span>
  </>;
}

export function CopyButton({ value, label }: { value: string; label: string }) {
  const [state, setState] = useState("");
  async function copy() {
    try {
      await navigator.clipboard.writeText(value);
      setState("Copied");
    } catch {
      setState("Select and copy manually");
    }
    setTimeout(() => setState(""), 2000);
  }
  return <Button className="secondary small" title={"Copy " + label + " to the clipboard"} onClick={copy}>
    {state === "Copied" ? <Check/> : <Copy/>}{state || "Copy " + label}
  </Button>;
}

export function Secret({ id, label, value, onChange, placeholder }: {
  id: string; label: string; value: string; onChange: (value: string) => void; placeholder: string;
}) {
  const [visible, setVisible] = useState(false);
  const action = (visible ? "Hide " : "Show ") + label;
  return <div className="field">
    <label htmlFor={id}>{label}</label>
    <div className="secret">
      <input id={id} type={visible ? "text" : "password"} autoComplete="off" spellCheck={false}
        value={value} placeholder={placeholder} onChange={e => onChange(e.target.value)} />
      <Button title={action} aria-label={action} onClick={() => setVisible(!visible)}>
        {visible ? <EyeOff/> : <Eye/>}
      </Button>
    </div>
  </div>;
}

export function Disclosure({ label, title, children }: {
  label: ReactNode; title: string; children: ReactNode;
}) {
  return <details>
    <summary title={title}><span>{label}</span><ChevronDown/></summary>
    <div className="stack">{children}</div>
  </details>;
}

export function JsonView({ value }: { value: unknown }) {
  let data = value;
  if (typeof data === "string") {
    try { data = JSON.parse(data); } catch { /* Keep plain text as supplied. */ }
  }
  return <pre>{typeof data === "string" ? data : JSON.stringify(data, null, 2)}</pre>;
}
