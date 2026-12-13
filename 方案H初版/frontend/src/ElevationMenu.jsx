/*
 * From Uiverse.io by barisdogansutcu - https://uiverse.io/barisdogansutcu/fuzzy-bullfrog-72
 * MIT License, Copyright (c) barisdogansutcu (Barış Doğan Sütçü)
 */
/*
 * From Uiverse.io by Spacious74 - https://uiverse.io/Spacious74/moody-owl-18
 * MIT License, Copyright (c) Spacious74 (VishalS)
 */
/*
 * From Uiverse.io by Gaurav-WebDev - https://uiverse.io/Gaurav-WebDev/tall-mayfly-60
 * MIT License, Copyright (c) Gaurav-WebDev (Gaurav Sharma)
 */
import { useState } from "react";
import "./ElevationMenu.css";

// Coordinates use a 400 × 460 dial. Keep the beam, its travelling
// index and the button centres on the same circular arc.
const nodes = { run: -18, configure: 0, results: 18 };
function point(angle, radius = 390) {
  const rad = angle * Math.PI / 180;
  return [radius * Math.cos(rad) - 330, radius * Math.sin(rad) + 230];
}
const ticks = Array.from({ length: 41 }, (_, i) => {
  const angle = 1.5 * (i - 20);
  if (Object.values(nodes).some(node => Math.abs(node - angle) < 3)) return null;
  return <line key={angle} x1={i % 4 === 0 ? 371 : 377} x2="381" transform={`rotate(${angle})`} opacity={i % 4 === 0 ? .8 : .42} />;
});

function ElevationScale({ highlight }) {
  return (
    <svg className="elevation-scale" viewBox="0 0 400 460" aria-hidden="true" focusable="false" fill="none">
      <g stroke="currentColor" strokeLinecap="round">
        <path strokeWidth="1.1" d={`M${point(-34)} A390 390 0 0 1 ${point(34)}`} />
        <g transform="translate(-330 230)" strokeWidth="1">{ticks}</g>
      </g>
      <g className="elevation-index" data-visible={Boolean(highlight)}
        style={{ transform: `rotate(${nodes[highlight] ?? 0}deg)` }}>
        <path stroke="#bce3ff" strokeWidth="2" strokeLinecap="round"
          d={`M${point(-5.4, 364)} A364 364 0 0 1 ${point(5.4, 364)}`} />
        <circle cx="34" cy="230" r="3" fill="#fff" />
      </g>
    </svg>
  );
}

export function ElevationMenu({ entries, onOpen }) {
  const [highlight, setHighlight] = useState(null);

  function followPointer(event) {
    if (event.pointerType === "touch") return;
    const action = event.target.closest("button")?.dataset.action ?? null;
    if (highlight !== action) setHighlight(action);
  }

  function returnToFocus(event) {
    const focused = event.currentTarget.querySelector("button:focus-visible");
    setHighlight(focused?.dataset.action ?? null);
  }

  return (
    <div
      id="main-entries"
      className="entries elevation-menu"
      onPointerOver={followPointer}
      onPointerMove={followPointer}
      onPointerLeave={returnToFocus}
      onPointerCancel={returnToFocus}
      onFocus={(event) => {
        if (event.target.matches(":focus-visible")) setHighlight(event.target.dataset.action);
      }}
      onBlur={(event) => {
        const action = event.target.dataset.action;
        setHighlight((current) => current === action ? null : current);
      }}
    >
      <ElevationScale highlight={highlight} />
      {entries.map(({ id, title, icon: Icon }, index) => {
        const [x, y] = point(nodes[id]);
        return (
          <button
            key={id}
            type="button"
            className="elevation-entry"
            style={{ left: `${x / 4}%`, top: `${y / 4.6}%`, "--entry-delay": `${90 + index * 75}ms` }}
            data-action={id}
            data-highlighted={highlight === id}
            aria-haspopup="dialog"
            onPointerDown={(event) => {
              if (event.pointerType === "touch") setHighlight(id);
            }}
            onPointerUp={(event) => {
              if (event.pointerType === "touch") setHighlight(null);
            }}
            onClick={(event) => onOpen(id, event.currentTarget)}
          >
            <span className="elevation-marker" aria-hidden="true" />
            <span className="elevation-label">
              <Icon className="entry-icon" weight={id === "run" ? "fill" : "regular"} focusable="false" aria-hidden="true" />
              <span className="entry-title">{title}</span>
              <svg className="entry-forward" aria-hidden="true" width="26" height="24" viewBox="0 0 26 24" fill="none"
                stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
                <path d="M14 5.5 20.5 12 14 18.5" />
                <path className="entry-stem" d="M20 12H3" />
              </svg>
            </span>
          </button>
        );
      })}
    </div>
  );
}
