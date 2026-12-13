import { STATIONS, PRIORITY } from "./toyInstance.js";

// Diagram positions stay fixed while bids are rerouted. The connections come
// exclusively from the snapshot being played, never from a geographic track.
const stations = [[107,342], [237,285], [362,366]];
const targets = [[119,111],[218,67],[373,82],[416,157],[64,202],
  [253,145],[433,227],[158,171],[297,82],[330,194]];

export function RelayDiagram({ inst, step, selected, onSelect, playing }) {
  const available = ["evolve","sort"].includes(step.phase);
  const links = available ? inst.windows : step.ghosts ?? step.tasks;
  const caption = available ? "可见关系" : step.ghosts ? "本轮出价" : "已排任务";
  const live = links.filter(item => selected == null || item.s === selected);
  const lit = new Set(live.map(item => item.t));
  return (
    <figure className="relay" data-playing={playing} aria-label="演示目标与站点的关系示意">
      <svg viewBox="0 0 500 500" aria-hidden="true" fill="none">
        <g className="relay__orbit">
          <path d="M-25 208 Q174 -7 367 79T554 211"/>
          <path d="M-12 251 Q240 49 525 230"/>
          <path d="M-25 94 Q290 334 543 155" strokeDasharray="1 6" />
        </g>
        {links.map(({s,t}) => {
          const [x,y] = targets[t], [a,b] = stations[s];
          const d = `M${x} ${y} Q${(x+a)/2+(x-a)*.16} ${(y+b)/2-12} ${a} ${b}`;
          return <g key={s + "-" + t} className={`relay__ray algo-tone--${PRIORITY[inst.targets[t].P].tone}`}
            opacity={selected != null && selected !== s ? .07 : 1}>
            <path d={d} stroke="currentColor" opacity={available ? .33 : .63} strokeDasharray={available ? "2 4" : undefined} />
            {!available && <path d={d} className="relay__signal" pathLength="100" style={{animationDelay: `-${(t*.71)%3}s`}} />}
          </g>;
        })}
        {inst.targets.map(({id,name,P}) => {
          const [x,y] = targets[id];
          return <g key={id} transform={`translate(${x} ${y})`} className={`relay__star algo-tone--${PRIORITY[P].tone}`}
            opacity={lit.has(id) ? 1 : .35}>
            <circle r="10" stroke="currentColor" strokeOpacity=".4"/>
            <circle r="4.3" fill="currentColor" className="relay__bulb" />
            <text textAnchor="middle" y="-17">{name}</text>
          </g>;
        })}
      </svg>
      {STATIONS.map(({id, name}) => (
        <button key={id} type="button" className="relay__station" aria-label={`高亮${name}关联目标`}
          aria-pressed={selected === id} onClick={() => onSelect(selected === id ? null : id)}
          style={{left: stations[id][0]/5+"%",top: stations[id][1]/5+"%"}}>
          <i /><span data-number={STATIONS[id].short}>{name}</span>
        </button>
      ))}
      <figcaption>{selected == null ? caption : STATIONS[selected].name + " · " + caption}示意</figcaption>
    </figure>
  );
}
