import { useLayoutEffect, useRef, useState } from "react";
import "./InterfaceMotion.css";

export function MotionReveal({ id, open, children, className = "", revealOnOpen = false }) {
  const block = useRef(null);
  const wasOpen = useRef(open);
  useLayoutEffect(() => {
    const changed = open !== wasOpen.current;
    wasOpen.current = open;
    if (!revealOnOpen || !open || !changed) return;
    const element = block.current;
    const body = element.closest(".workspace-drawer__body");
    if (!body) return;
    // Scroll within the sheet only, after the expanding row has its final height.
    let active = true;
    const expanding = element.getAnimations().filter(motion => motion.transitionProperty === "grid-template-rows");
    Promise.allSettled(expanding.map(motion => motion.finished)).then(() => {
      if (!active) return;
      const frame = body.getBoundingClientRect();
      const bounds = element.getBoundingClientRect();
      const footer = body.querySelector(".plan-config__footer");
      const bottom = footer && getComputedStyle(footer).position === "sticky"
        ? footer.getBoundingClientRect().top : frame.bottom;
      const distance = Math.min(bounds.bottom + 10 - bottom, bounds.top - frame.top - 58);
      if (distance > 0) body.scrollBy({
        top: distance, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
      });
    });
    return () => { active = false; };
  }, [open, revealOnOpen]);
  return (
    <div id={id} ref={block} className={`motion-reveal ${className}`} data-open={open} aria-hidden={!open} inert={!open}>
      <div className="motion-reveal__clip">{children}</div>
    </div>
  );
}

export function useMotionDialog(onClose, returnFocusRef, initialFocusRef) {
  const ref = useRef(null);
  const nextAction = useRef(null);
  const [closing, setClosing] = useState(false);

  useLayoutEffect(() => {
    const dialog = ref.current;
    const trigger = returnFocusRef?.current ?? document.activeElement;
    dialog.showModal();
    initialFocusRef?.current?.focus({ preventScroll: true });
    return () => {
      dialog.close();
      if (trigger?.isConnected) trigger.focus({ preventScroll: true });
    };
  }, [returnFocusRef, initialFocusRef]);

  useLayoutEffect(() => {
    if (!closing) return;
    let active = true;
    const exits = ref.current.getAnimations().filter(animation => ["transform", "opacity"].includes(animation.transitionProperty));
    Promise.allSettled(exits.map(animation => animation.finished)).then(() => {
      if (active) (nextAction.current ?? onClose)();
    });
    return () => { active = false; };
  }, [closing, onClose]);

  function dismiss(after) {
    if (closing) return;
    nextAction.current = after;
    setClosing(true);
  }
  return { ref, closing, dismiss };
}
