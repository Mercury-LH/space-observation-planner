// A short, tuned glass strike with a felted attack. The frequencies of the
// three workspaces form one chord, even if a pointer crosses them rapidly.
const D = 293.665, F = 369.994, A = 440;
const cues = {
  run:       [[0,D,.45], [.072,A,.47], [.157,2*D,.62]],
  configure: [[0,F,.27], [.079,2*F,.36]],
  results:   [[0,A,.45], [.056,2*D,.52], [.128,2*F,.61]],
  save:      [[0,A,.25], [.075,2*D,.38]],
  download:  [[0,2*D,.26], [.071,A,.31]],
  close:     [[0,F,.18], [.051,D,.22]],
  on:        [[0,2*D,.18], [.052,2*A,.28]],
  off:       [[0,A,.19]],
  tap:       [[0,1.5*D,.145]],
  touchRun:  [[0,2*D,.16]],
  touchConfig: [[0,2*F,.16]],
  touchResults: [[0,2*A,.16]],
};

export const hoverCue = { run: "touchRun", configure: "touchConfig", results: "touchResults" };

export function soundFor(control) {
  if (control.matches(":disabled, [aria-disabled=true], [data-muted-control]")) return null;
  if (control.matches(".elevation-entry")) return control.dataset.action;
  if (control.matches("[data-cue=run]")) return "run";
  if (control.matches("[aria-label^=关闭]")) return "close";
  if (control.matches("[download], [data-cue=download]")) return "download";
  if (control.matches("button[type=submit]")) return "save";
  if (control.matches("[role=switch]")) return control.getAttribute("aria-checked") === "true" ? "off" : "on";
  if (control.matches("input[type=checkbox]")) return control.checked ? "on" : "off";
  return "tap";
}

function strike(ctx, output, start, frequency, duration, level) {
  const osc = ctx.createOscillator(), envelope = ctx.createGain();
  osc.frequency.setValueAtTime(frequency * 1.012, start);
  osc.frequency.exponentialRampToValueAtTime(frequency, start + .027);
  envelope.gain.setValueAtTime(0, start);
  envelope.gain.linearRampToValueAtTime(level, start + .009);
  envelope.gain.exponentialRampToValueAtTime(.00002, start + duration);
  osc.connect(envelope).connect(output);
  osc.start(start);
  osc.stop(start + duration + .01);
}

export function playCue(ctx, output, name, at = ctx.currentTime) {
  const soft = name.startsWith("touch");
  const launch = name === "run" || name === "configure" || name === "results";
  const notes = cues[name] ?? cues.tap;
  const level = soft ? .029 : launch ? .093 : .069;
  for (const [offset, note, duration] of notes) {
    const t = at + offset;
    strike(ctx, output, t, note, duration, level);
    strike(ctx, output, t, note*2.008, duration*.58, level*.19);
    strike(ctx, output, t, note*3.93, duration*.24, level*.043);
    if (launch) strike(ctx, output, t+.11, note*1.003, duration*1.33, level*.13);
  }
  if (launch) {
    // A soft low transient starts the flight. Its tail clears the next gesture.
    const osc = ctx.createOscillator(), envelope = ctx.createGain();
    osc.frequency.setValueAtTime(173, at);
    osc.frequency.exponentialRampToValueAtTime(78, at + .24);
    envelope.gain.setValueAtTime(0, at);
    envelope.gain.linearRampToValueAtTime(.079, at+.023);
    envelope.gain.exponentialRampToValueAtTime(.00002, at+.44);
    osc.connect(envelope).connect(output);
    osc.start(at); osc.stop(at+.45);
  }
}

