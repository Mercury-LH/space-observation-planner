import { useId, useRef } from "react";
import { XIcon } from "@phosphor-icons/react";
import { useMotionDialog } from "./InterfaceMotion";
import "./AuxiliaryDialog.css";

function onBackdrop(event) {
  const dialog = event.currentTarget;
  if (event.target !== dialog) return false;
  const { left, right, top, bottom } = dialog.getBoundingClientRect();
  return event.clientX < left || event.clientX > right || event.clientY < top || event.clientY > bottom;
}

export function AuxiliaryDialog({ title, subtitle, onClose, children, returnFocusRef, variant }) {
  const heading = useRef(null);
  const { ref: dialogRef, closing, dismiss } = useMotionDialog(onClose, returnFocusRef, heading);
  const backdropDown = useRef(false);
  const titleId = useId();
  const descriptionId = useId();

  return (
    <dialog ref={dialogRef} className="dialog auxiliary-dialog motion-dialog" data-variant={variant} data-closing={closing || undefined}
      aria-labelledby={titleId} aria-describedby={subtitle ? descriptionId : undefined}
      onCancel={event => { event.preventDefault(); dismiss(); }}
      onPointerDown={event => { backdropDown.current = onBackdrop(event); }}
      onClick={event => {
        if (backdropDown.current && onBackdrop(event)) dismiss();
        backdropDown.current = false;
      }}>
      <div className="dialog-head">
        <div>
          <h2 ref={heading} tabIndex={-1} id={titleId}>{title}</h2>
          {subtitle && <p id={descriptionId}>{subtitle}</p>}
        </div>
        <button type="button" className="icon-button" aria-label="关闭面板" onClick={() => dismiss()}>
          <XIcon size={21} aria-hidden="true" />
        </button>
      </div>
      <div className="dialog-body">{typeof children === "function" ? children(dismiss) : children}</div>
    </dialog>
  );
}
