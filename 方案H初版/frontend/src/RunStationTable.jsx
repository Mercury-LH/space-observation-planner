import { memo, useRef, useState } from "react";
import { GlobeHemisphereEastIcon, TableIcon, MapPinIcon } from "@phosphor-icons/react";
import land from "./landDots.json";
import { stationInfo } from "./stations";
import "./RunStationTable.css";

// The basemap and buttons share the same 360° × 154° projection. A single
// stroke per intensity avoids creating thousands of animated DOM elements.
const coast = ["1", "2", "3"].map(level => land.map((row, y) =>
  Array.from(row, (value, x) => value === level ? `M${x*2+1} ${y*2+3}h.01` : "").join("")
).join(""));

const Atlas = memo(function Atlas() {
  return (
    <svg viewBox="0 0 360 154" fill="none" aria-hidden="true">
      <path d="M60 0v154M120 0v154M180 0v154M240 0v154M300 0v154M0 26h360M0 56h360M0 86h360M0 116h360M0 146h360"
        stroke="#96c6fc" opacity=".14" strokeWidth=".45" strokeDasharray="1 2" />
      {coast.map((d, k) => <path key={k} d={d} stroke="#98c9fa"
        opacity={[.43, .58, .71][k]} strokeWidth="1.23" strokeLinecap="round" />)}
    </svg>
  );
});

export default function RunStationTable({ stations }) {
  const [detail, setDetail] = useState(false);
  const [pinned, setPinned] = useState(null);
  const [hover, setHover] = useState(null);
  const sites = stations.map(stationInfo);
  const peak = Math.max(1, ...sites.map(site => site.altitudeM));
  const map = useRef(null);
  function showStation(id) {
    setPinned(id);
    setHover(null);
    setDetail(false);
    requestAnimationFrame(() => map.current?.querySelector('[aria-pressed="true"]')?.focus({ preventScroll: true }));
  }
  const selected = sites.find(site => site.id === pinned) ?? sites[0];
  const active = sites.find(site => site.id === hover) ?? selected;
  return (
    <section className="run-site-list" aria-labelledby="run-site-label">
      <header>
        <h4 id="run-site-label">参与站点 <span>{sites.length}</span></h4>
        <button className="inline-control" type="button" onClick={() => setDetail(value => !value)}>
          {detail ? <><GlobeHemisphereEastIcon />站点地图</> : <><TableIcon />站点列表</>}
        </button>
      </header>
      {detail ? (
        <div className="site-table motion-content" tabIndex={0} role="region" aria-label="站址坐标">
          <table aria-labelledby="run-site-label">
            <thead><tr>{["站点","经度","纬度","海拔"].map(label => <th key={label} scope="col">{label}</th>)}</tr></thead>
            <tbody>{sites.map(site =>
              <tr key={site.id} data-current={site === selected}>
                <th scope="row"><button type="button" onClick={() => showStation(site.id)} aria-label={"在地图上查看" + site.name}>
                  <MapPinIcon aria-hidden="true" />{site.name}</button></th>
                <td>{site.lng}</td><td>{site.lat}</td><td>
                  <span className="altitude-bar" aria-hidden="true" style={{"--alt": site.altitudeM / peak}} />{site.altitude}</td></tr>)}</tbody>
          </table>
        </div>
      ) : (
        <div className="site-geography motion-content">
          <div ref={map} className="site-atlas" role="group" aria-label="选择站点查看经纬度与海拔">
            <Atlas />
            {sites.map(site => (
              <button type="button" key={site.id} aria-label={site.name}
                style={{left: `${(site.east + 180) * 100 / 360}%`, top: `${(86 - site.north) * 100 / 154}%`}}
                aria-pressed={site === selected}
                data-active={site === active}
                onMouseEnter={() => setHover(site.id)} onMouseLeave={() => setHover(null)}
                onClick={() => { setPinned(site.id); setHover(null); }}
                onFocus={() => setHover(site.id)} onBlur={() => setHover(null)}>
                <span />
              </button>
            ))}
          </div>
          {active && <div className="site-readout" aria-live="polite">
            <strong><MapPinIcon aria-hidden="true" weight="duotone" />{active.name}</strong>
            <span>{active.lng}</span><span>{active.lat}</span><span>{active.altitude}</span>
          </div>}
        </div>
      )}
    </section>
  );
}
