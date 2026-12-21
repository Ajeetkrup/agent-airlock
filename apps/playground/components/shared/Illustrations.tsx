import type { PackId } from "@/lib/types";

export function Brand() {
  return <div className="brand">
    <svg width="32" height="35" viewBox="0 0 36 38" aria-hidden="true">
      <path fill="#5446db" d="M18 1 34 7v10c0 10-7 16-16 20C9 33 2 27 2 17V7z"/>
      <path fill="#8379ff" d="m18 1 16 6v10c0 10-7 16-16 20z"/>
      <path fill="white" d="m7 24 9-17h4l9 17h-5l-6-12-6 12zM15.5 24l2.5-5 2.5 5z"/>
    </svg>AgentAirlock
  </div>;
}

const colors = {
  fintech: ["#c1c8ff", "#7b80ef", "#4a45c2"],
  clinical: ["#a4eedc", "#43bda4", "#138478"],
  sql: ["#aedaff", "#5ea5fb", "#2964cc"],
  ops: ["#ffd6a6", "#fa9957", "#dc662c"],
};

export function ScenarioArt({ id }: { id: PackId }) {
  const [light, mid, dark] = colors[id];
  const gradient = "url(#art-" + id + ")";
  return <svg className="scenario-art" viewBox="0 0 72 72" aria-hidden="true">
    <defs>
      <linearGradient id={"art-" + id} x1="0%" y1="0%" x2="85%" y2="100%">
        <stop stopColor={light}/><stop offset="1" stopColor={mid}/>
      </linearGradient>
    </defs>
    <ellipse cx="36" cy="62" rx="30" ry="4" fill={dark} opacity=".1"/>
    {id === "fintech" && <>
      <path fill={dark} d="M9 53h51l4 5v4H6v-4z"/>
      <rect x="6" y="56" width="56" height="4" rx="1" fill={mid}/>
      <rect x="10" y="51" width="48" height="5" rx="1" fill={light}/>
      {[13,25,37,49].map(x => <g key={x}>
        <rect x={x} y="26" width="7" height="25" fill={gradient}/>
        <path d={"M" + (x + 6) + " 27v23"} stroke={dark} strokeWidth="2"/>
        <rect x={x-1} y="48" width="9" height="3" fill={mid}/>
      </g>)}
      <path fill={dark} d="M5 22 34 7l29 15v6H5z"/>
      <path fill={gradient} d="M4 21 33 5l29 16v4H4z"/>
      <path d="M11 21 33 9l22 12z" fill={dark} opacity=".83"/>
      <circle cx="33" cy="16" r="3" fill="#fff"/>
      <circle cx="56" cy="52" r="12" fill="#e49c37"/>
      <circle cx="54" cy="51" r="11" fill="#ffd46c" stroke="#fff1b3" strokeWidth="2"/>
      <path d="M57 47q-6-3-6 1t4 3q4 1 2 4t-7 0m4-11v14" fill="none" stroke="#b77a20" strokeWidth="2" strokeLinecap="round"/>
    </>}
    {id === "clinical" && <>
      <g transform="rotate(-8 34 35)">
        <rect x="13" y="9" width="43" height="54" rx="6" fill={dark}/>
        <rect x="11" y="7" width="43" height="54" rx="6" fill={gradient}/>
        <rect x="16" y="13" width="33" height="43" rx="3" fill="white"/>
        <path fill={dark} d="M23 9h4a5 5 0 0 1 10 0h5v7H23z"/>
        <circle cx="32" cy="9" r="2" fill={light}/>
        <path stroke={mid} strokeWidth="5" d="M32 21v14m-7-7h14"/>
        <path stroke={light} strokeWidth="3" strokeLinecap="round" d="M22 41h20M22 48h13"/>
      </g>
      <path fill="#f77682" stroke="white" strokeWidth="1.5" d="M54 63q-20-15-12-22 6-5 12 2 6-7 12-2 8 7-12 22Z"/>
      <path d="M42 50h7l3-5 3 10 3-5h7" fill="none" stroke="white" strokeWidth="2"/>
    </>}
    {id === "sql" && <>
      {[45,29,13].map(y => <g key={y}>
        <path fill={dark} d={"M9 "+y+"v12c0 12 45 12 45 0v-12z"}/>
        <path fill={gradient} d={"M9 "+y+"v10c0 12 45 12 45 0v-10z"}/>
        <ellipse cx="31.5" cy={y} rx="22.5" ry="8.8" fill={light} stroke="#e9f5ff" strokeWidth="1.4"/>
        <circle cx="17" cy={y+11} r="1.7" fill="#fff"/>
      </g>)}
      <rect x="33" y="37" width="35" height="25" rx="4" fill="#2358b5"/>
      <rect x="33" y="35" width="34" height="25" rx="4" fill="white" stroke={mid} strokeWidth="1.5"/>
      <path d="M39 55v-6m7 6V44m7 11v-9m7 9V40" stroke={mid} strokeWidth="4"/>
    </>}
    {id === "ops" && <>
      {[12,29,46].map(y => <g key={y}>
        <rect x="8" y={y} width="48" height="16" rx="4" fill="#58668c"/>
        <rect x="6" y={y-2} width="48" height="16" rx="4" fill="#abb9d7"/>
        <path d={"M11 "+(y+6)+"h17"} stroke="#67769b" strokeWidth="3" strokeLinecap="round"/>
        <circle cx="46" cy={y+6} r="2.5" fill="#fff"/>
        <circle cx="38" cy={y+6} r="2.5" fill="#fff"/>
      </g>)}
      <path fill={dark} d="M51 33q3-5 6 0l14 25q2 5-4 5H40q-6 0-4-5z"/>
      <path fill={gradient} stroke="white" strokeWidth="1.7" d="M49 31q3-5 6 0l14 25q2 5-4 5H38q-6 0-4-5z"/>
      <path stroke="#fff" strokeLinecap="round" strokeWidth="4.5" d="M52 40v8m0 7v.1"/>
    </>}
  </svg>;
}

// The two pages show the same request before and after the privacy check.
export function PrivacyArt() {
  return <svg className="privacy-art" viewBox="0 0 340 154" aria-hidden="true">
    <defs>
      <linearGradient id="shield" x2=".9" y2="1">
        <stop stopColor="#a69cff"/><stop offset=".54" stopColor="#7168ef"/><stop offset="1" stopColor="#463aca"/>
      </linearGradient>
      <linearGradient id="sheet" x2=".2" y2="1">
        <stop stopColor="#fff"/><stop offset="1" stopColor="#eceeff"/>
      </linearGradient>
      <radialGradient id="aura"><stop stopColor="#dad8ff"/><stop offset="1" stopColor="#f4f3ff" stopOpacity="0"/></radialGradient>
      <filter id="lift" x="-50%" width="200%" y="-40%" height="200%">
        <feDropShadow dx="0" dy="7" stdDeviation="6" floodColor="#4d4fba" floodOpacity=".17"/>
      </filter>
    </defs>
    <ellipse cx="170" cy="80" rx="170" ry="76" fill="url(#aura)"/>
    <path stroke="#a5a6e5" d="M74 80h190" strokeWidth="2" strokeDasharray="3 5"/>
    {[110,224].map(x=><path key={x} d={"M"+x+" 75l5 5-5 5"} fill="none" stroke="#9597dc" strokeWidth="2"/>)}
    {[false,true].map(hidden=><g key={String(hidden)} transform={"translate("+(hidden?247:31)+" 42) rotate("+(hidden?7:-7)+" 31 38)"} filter="url(#lift)">
      <path d="M6 0h38l18 18v52q0 6-6 6H6q-6 0-6-6V6q0-6 6-6Z" fill="url(#sheet)" stroke="#c6caf0" strokeWidth="1.5"/>
      <path d="M44 0v13q0 5 5 5h13" fill="#d9dafa"/>
      <path d="M12 20h18M12 32h38M12 44h36M12 56h26" stroke="#c3c8eb" strokeWidth="4" strokeLinecap="round"/>
      <path d="M26 32h22M12 56h18" stroke={hidden?"#6661c9":"#ffa99b"} strokeWidth="7" strokeLinecap="round"/>
    </g>)}
    <g filter="url(#lift)">
      <path d="M170 23q19 13 44 17v30q0 38-44 59-44-21-44-59V40q25-4 44-17Z" fill="#dbdaff" stroke="white" strokeWidth="3"/>
      <path d="M170 30q19 12 38 15v25q0 34-38 52-38-18-38-52V45q19-3 38-15Z" fill="url(#shield)" stroke="#635be0" strokeWidth="1.5"/>
      <path d="M170 33v85q-35-17-35-48V47q17-3 35-14" fill="white" opacity=".14"/>
      <path d="m151 74 13 13 25-28" stroke="white" strokeWidth="8" strokeLinecap="round" strokeLinejoin="round" fill="none"/>
    </g>
    <path d="m98 22 2 7 7 2-7 2-2 7-2-7-7-2 7-2zm128 85 2 5 5 2-5 2-2 5-2-5-5-2 5-2z" fill="#aba6fa"/>
    <circle cx="243" cy="27" r="3" fill="#c0c5fc"/><circle cx="117" cy="119" r="3" fill="#c0c5fc"/>
  </svg>;
}
