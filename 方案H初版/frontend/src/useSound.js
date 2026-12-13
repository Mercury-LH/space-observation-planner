import { useEffect, useRef, useState } from "react";
import { hoverCue, playCue, soundFor } from "./sonics";

const preference = "obsplan-button-sound";
function readPreference() {
  try { return localStorage.getItem(preference) !== "off"; }
  catch { return true; }
}

export function useSound() {
  const [enabled, setEnabled] = useState(readPreference);
  const channel = useRef(null);
  const lastHover = useRef(-Infinity);
  const supported = Boolean(window.AudioContext || window.webkitAudioContext);

  useEffect(() => () => {
    channel.current?.ctx.close().catch(() => {});
    channel.current = null;
  }, []);

  function play(name, unlock = false) {
    if (!name || !supported || document.hidden) return;
    try {
      if (!channel.current) {
        if (!unlock) return;
        const Context = window.AudioContext || window.webkitAudioContext;
        const ctx = new Context({ latencyHint: "interactive" });
        const gain = ctx.createGain();
        gain.connect(ctx.destination);
        channel.current = { ctx, gain };
      }
      const { ctx, gain } = channel.current;
      if (ctx.state !== "running") {
        if (!unlock) return;
        ctx.resume().catch(() => {});
      }
      gain.gain.setTargetAtTime(1, ctx.currentTime, .005);
      playCue(ctx, gain, name);
    } catch { /* An audio policy or a missing output must not block planning. */ }
  }

  function toggle() {
    const next = !enabled;
    setEnabled(next);
    try { localStorage.setItem(preference, next ? "on" : "off"); } catch { /* Session only. */ }
    if (next) play("on", true);
    else if (channel.current) {
      const { ctx, gain } = channel.current;
      gain.gain.setTargetAtTime(0, ctx.currentTime, .01);
    }
  }

  // Capture before the drawer unmounts the clicked node. A native click
  // covers Enter, Space, taps and mouse clicks without synthesising repeats.
  function onClickCapture(event) {
    if (!enabled) return;
    const target = event.target.closest("button, a[href], input[type=checkbox], input[type=radio]");
    if (target) play(soundFor(target), true);
  }
  function onPointerOverCapture(event) {
    if (!enabled || event.pointerType !== "mouse") return;
    const entry = event.target.closest(".elevation-entry");
    if (!entry || (event.relatedTarget instanceof Node && entry.contains(event.relatedTarget)) || performance.now() - lastHover.current < 105) return;
    lastHover.current = performance.now();
    play(hoverCue[entry.dataset.action]);
  }
  return { enabled, supported, toggle, onClickCapture, onPointerOverCapture };
}
