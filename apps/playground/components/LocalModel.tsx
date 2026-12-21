"use client";

import { useEffect, useRef, useState } from "react";
import { CheckCircle2, Cpu, Download, Trash2 } from "lucide-react";
import type { Wllama } from "@wllama/wllama";
import type { PackConfig, SimulateRequest, TaintReason } from "@/lib/types";
import { AirlockApiError, prepareLocalInput } from "@/lib/api-client";
import {
  MODELS, downloadModel, hasStorage, inspectDevice, modelSize,
  recommendedModel, removeModel, type LocalModel,
} from "@/lib/local-models";
import { Button, Disclosure } from "./shared/Controls";

type Device = Awaited<ReturnType<typeof inspectDevice>>;

export function useLocalModel() {
  const [device, setDevice] = useState<Device>();
  const [unsupported, setUnsupported] = useState(false);
  const [manualRAM, setManualRAM] = useState("");
  const [selection, setSelection] = useState<LocalModel>();
  const [progress, setProgress] = useState<number | null>(null);
  const [managing, setManaging] = useState(false);
  const [problem, setProblem] = useState("");
  const [phase, setPhase] = useState("");
  const [loaded, setLoaded] = useState(false);
  const active = useRef<Wllama | null>(null);
  const pending = useRef<AbortController | null>(null);

  const budget = Number(manualRAM) || (device?.reported ? device.reported / 2 : 1.5);
  const recommended = device && recommendedModel(budget, device.free, device.saved);
  const cached = MODELS.find(m => device?.saved.includes(m.id) && m.ram <= budget);
  const choice = selection ?? (manualRAM ? recommended : cached) ?? recommended ?? MODELS[MODELS.length - 1];
  const saved = !!device?.saved.includes(choice.id);
  const fits = saved || (!!device && hasStorage(choice, device.free));
  const enoughRAM = !manualRAM || choice.ram <= budget;
  const ready = saved && enoughRAM && !managing;

  useEffect(() => {
    let mounted = true;
    inspectDevice().then(info => {
      if (mounted) setDevice(info);
    }).catch(() => { if (mounted) setUnsupported(true); });
    return () => {
      mounted = false;
      pending.current?.abort();
      void active.current?.exit().catch(() => {});
      active.current = null;
    };
  }, []);

  function unload() {
    const engine = active.current;
    active.current = null;
    setLoaded(false);
    return engine?.exit().catch(() => {});
  }

  function select(model?: LocalModel) {
    void unload();
    setProblem("");
    setSelection(model);
  }

  async function install() {
    if (managing || !fits || !enoughRAM) return;
    const controller = new AbortController();
    pending.current = controller;
    setSelection(choice);
    setManaging(true);
    setProgress(0);
    setProblem("");
    try {
      await downloadModel(choice, controller.signal, setProgress);
      setDevice(await inspectDevice());
    } catch (error) {
      if (controller.signal.aborted) return;
      controller.abort();
      if (error instanceof Error && error.message === "integrity") {
        setProblem("The file didn’t match the publisher’s checksum. It was discarded. Try again.");
      } else if (error instanceof DOMException && error.name === "QuotaExceededError") {
        setProblem("There isn’t enough browser storage. Free some space or choose a smaller model.");
      } else {
        setProblem("Download failed. Check your internet connection and browser storage, then try again.");
      }
    } finally {
      setManaging(false);
      setProgress(null);
      pending.current = null;
    }
  }

  async function remove() {
    if (!saved || managing) return;
    setManaging(true);
    setProblem("");
    setSelection(choice);
    try {
      await unload();
      await removeModel(choice);
      setDevice(await inspectDevice());
    } catch {
      setProblem("Couldn’t remove the model. Close other tabs using it and try again.");
    } finally { setManaging(false); }
  }

  async function propose(request: SimulateRequest, sessionId: string, pack: PackConfig, markUntrusted: (value: boolean, reasons?: TaintReason[]) => void) {
    if (!ready || pending.current) throw new Error("Local model unavailable");
    const controller = new AbortController();
    pending.current = controller;
    const signal = controller.signal;
    let loading = true;
    try {
      setPhase("Loading " + choice.name + " into memory…");
      const runtime = await import("@/lib/local-engine");
      signal.throwIfAborted();
      if (!active.current) {
        const engine = await runtime.loadEngine(choice);
        if (signal.aborted) await engine.exit();
        signal.throwIfAborted();
        active.current = engine;
        setLoaded(true);
      }
      loading = false;
      setPhase("Hiding private details…");
      const input = await prepareLocalInput(request, sessionId, signal);
      markUntrusted(input.tainted, input.taint?.reasons);
      signal.throwIfAborted();
      setPhase(choice.name + " is reading the request on this device…");
      const answer = await runtime.suggestAction(active.current, pack, input, signal);
      return { proposal: { model: choice.id, tool_name: answer.tool_name }, summary: answer.summary };
    } catch (error) {
      if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
      if (error instanceof AirlockApiError) throw error;
      const type = error instanceof Error ? error.message : "";
      if (type === "missing") setDevice(await inspectDevice());
      if (type !== "context") await unload();
      const message = type === "context" ? "Shorten the request or action details to fit the model’s context." :
        type === "missing" ? "The browser cleared the saved model. Download it again." :
        loading ? "Close other apps, try a smaller Q8 model, or use a current desktop browser." :
        "The model didn’t return a valid action. Shorten the request or try another model.";
      throw new AirlockApiError({status: 0, code: "LOCAL_MODEL_ERROR", message});
    } finally {
      pending.current = null;
      setPhase("");
    }
  }

  return {
    device, unsupported, manualRAM, setManualRAM, recommended, choice, select, saved, fits, enoughRAM, aboveEstimate: !manualRAM && !!device?.reported && choice.ram > budget,
    ready, loaded, managing, problem, progress, phase, install, remove, unload, propose,
    cancel: () => pending.current?.abort(),
  };
}

export type LocalState = ReturnType<typeof useLocalModel>;

export function LocalModelPanel({local, busy}: {local: LocalState; busy: boolean}) {
  const {choice, device, progress, saved, recommended, managing, phase} = local;
  if (local.unsupported) return <div className="notice wait" role="alert">
    This browser can’t save a local model. Try a recent browser on HTTPS or localhost with site storage enabled, or use API key or Rules only.
  </div>;
  if (!device) return <div className="panel local-panel" role="status">Checking memory and browser storage…</div>;
  const percent = progress === null ? 0 : Math.floor(progress * 100 / choice.bytes);
  const disabled = busy || managing || !!phase;
  const size = modelSize(choice.bytes);
  return <section className="panel local-panel" aria-label="Local AI setup">
    <div className="local-controls">
      <div className="local-title">
        <Cpu/><div><h2>Run AI on this device</h2><small>No API key needed</small></div>
      </div>
      <label className="local-select">
        <span className="sr-only">Local model</span>
        <select disabled={disabled} value={choice.id} title="Choose an 8-bit model to store and run in this browser"
          onChange={e => local.select(MODELS.find(m => m.id === e.target.value))}>
          {MODELS.map(m => <option key={m.id} value={m.id}>
            {m.name} · Q8 · {modelSize(m.bytes)}{device.saved.includes(m.id) ? " · Saved" : recommended === m ? " · Recommended" : ""}
          </option>)}
        </select>
      </label>
      {progress !== null ? <Button className="secondary" title="Stop downloading and discard the partial file" onClick={local.cancel}>Cancel download</Button> :
        saved ? <div className="local-ready" role="status"><CheckCircle2/>{local.loaded ? "Loaded in memory" : "Saved in browser"}</div> :
        <Button className="primary" disabled={disabled || !local.fits || !local.enoughRAM} title={"Download " + choice.name + " Q8 from Hugging Face to this browser. No request text is sent."} onClick={local.install}>
          <Download/>Download {size}
        </Button>}
    </div>
    {progress !== null && <div className="model-progress" role="status">
      <progress max={choice.bytes} value={progress} aria-label="Download progress"/>
      <small>{percent}% · {modelSize(progress)} of {size}</small>
    </div>}
    {local.problem && <p role="alert" className="validation">{local.problem}</p>}
    {!local.fits && <p role="alert" className="validation">This model needs more storage. Choose a smaller model or free space in this browser.</p>}
    {!local.enoughRAM && <p role="alert" className="validation">This model exceeds the memory budget you selected. Choose a smaller model or free more RAM.</p>}
    {local.aboveEstimate && <p role="status" className="validation">This model may use more memory than your device can spare. Check your free RAM before running it.</p>}
    <div className="local-meta">
      <small>Allow about {choice.ram} GB of free RAM. AgentAirlock checks your request on its server.</small>
      <Disclosure label="Memory & storage" title="Adjust your RAM budget, check available storage or remove the saved model">
        <div className="model-details">
          <label className="field">Available RAM for AI
            <select value={local.manualRAM} disabled={disabled} onChange={e => {
              local.setManualRAM(e.target.value);
              local.select();
            }}>
              <option value="">Automatic estimate</option>
              {[1.5, 2, 3, 4, 6, 8].map(value => <option key={value} value={value}>{value} GB</option>)}
            </select>
          </label>
          <div><p>{device.reported ? "The browser estimates " + device.reported + " GB of total device RAM. Automatic mode budgets half for AI." :
            "This browser doesn’t report RAM. Automatic mode starts with the smallest model."} Actual free RAM can vary.</p>
            <small>{Number.isFinite(device.free) ? modelSize(device.free) + " of browser storage available. " : ""}
              Models stay on this device until removed or cleared by the browser. <a target="_blank" rel="noreferrer" href={"https://huggingface.co/" + choice.repo}>Model and license</a>
            </small>
          </div>
        </div>
        {saved && <div className="row">
          {local.loaded && <Button disabled={disabled} className="secondary small" title="Release RAM but keep the model saved in this browser" onClick={local.unload}>Free memory</Button>}
          <Button disabled={disabled} className="secondary small" title="Remove only this saved model from this browser and release its memory" onClick={local.remove}>
            <Trash2/>Remove {choice.name} ({size})
          </Button>
        </div>}
      </Disclosure>
    </div>
  </section>;
}
