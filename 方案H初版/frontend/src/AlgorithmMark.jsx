// Small line drawings of coordinated bids, a branching search, and fixed ordering.
export function AlgorithmMark({ algorithm }) {
  const shape = {
    H: <>
      <path d="M3 24Q13 -3 23 14T43 10 M3 11Q12 29 23 14T43 23" />
      <path d="M3 18H43" opacity=".39" strokeDasharray="1 3" />
      <circle cx="23" cy="14" r="3" /><circle cx="43" cy="10" r="2" />
    </>,
    E: <>
      <path d="M4 23H10C21 23 13 7 26 7H41 M6 13H14C25 13 22 23 33 23H41" />
      <circle cx="4" cy="23" r="2" /><circle cx="26" cy="7" r="3" /><circle cx="34" cy="23" r="2.5" />
    </>,
    B: <>
      <path d="M5 7H36 M5 16H26 M5 25H16" />
      <circle cx="36" cy="7" r="3"/><circle cx="26" cy="16" r="2.5"/><circle cx="16" cy="25" r="2"/>
    </>,
  };
  return <svg className="algorithm-mark" viewBox="0 0 48 32" width="48" height="32"
    fill="none" stroke="currentColor" strokeLinecap="round" strokeWidth="1.7" aria-hidden="true">
    {shape[algorithm] ?? <path d="M3 16H15L20 6L28 26L33 16H44" />}
  </svg>;
}
