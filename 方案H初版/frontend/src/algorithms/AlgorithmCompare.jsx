import { useState } from "react";
import { ArrowRightIcon } from "@phosphor-icons/react";
import { ALGORITHMS, REAL_RESULTS } from "./content";
import { AlgorithmMark } from "../AlgorithmMark";

const models = ["H","E","B"];

export function Compare({ inst, runs, Gantt, revisit }) {
  const [history, setHistory] = useState(false);
  const [metric, setMetric] = useState("综合指标");
  const fields = ["覆盖目标", "得分", "综合指标", ...(history ? ["用时"] : [])];
  const rows = models.map((algo,i) => {
    const { metrics: m } = runs[algo].final;
    const series = history ? REAL_RESULTS.rows[i].slice(1) : [m.covered, m.score.toFixed(1), m.combined.toFixed(3)];
    return { algo, series, value: parseFloat(series[fields.indexOf(metric)]) };
  });
  const max = Math.max(...rows.map(r => r.value));
  const lead = metric === "用时" ? Math.min(...rows.map(r => r.value)) : max;
  const winners = rows.filter(r=>r.value===lead);
  const statement = winners.length === 1
    ? ALGORITHMS[winners[0].algo].title + "的" + metric + (metric === "用时" ? "最短" : "最高")
    : "有 " + winners.length + " 种算法的" + metric + "并列第一";
  return (
    <div className="algo-layout algo-compare motion-content">
      <aside className="algo-intro">
        <h3>三者对比</h3>
        <p>{history ? REAL_RESULTS.source : "三个站点在同一段 12 分钟里，如何安排 10 个目标？"}</p>
        <div className="algo-dataset" role="group" aria-label="对比数据集">
          {["演示实例","历史六天实验"].map((item,i)=><button type="button" key={item}
            aria-pressed={history===!!i} onClick={() => {setHistory(!!i); if(!i && metric==="用时") setMetric("综合指标");}}>{item}</button>)}
        </div>
        <div className="compare-planet" aria-hidden="true">
          <svg viewBox="0 0 500 500" fill="none">
            {[0,1,2].map((k) => <g key={k} transform={`rotate(${[13,-28,-8][k]} 230 265)`}>
              <ellipse cx="225" cy="270" rx={220+k*14} ry={60+k*26} stroke="#a9d8ff" opacity=".45"/>
              <ellipse className="compare-planet__light" cx="225" cy="270" rx={220+k*14} ry={60+k*26}
                stroke={["#fff3d8","#abe5ff","#c4fffa"][k]} pathLength="100" style={{animationDelay: `-${k*4.05}s`}}/>
            </g>)}
          </svg>
        </div>
      </aside>
      <section className="compare-analysis">
        <div className="compare-tools">
          <h3>规划结果对比</h3>
          <div className="algo-dataset" role="group" aria-label="对比指标">
            {fields.map(item => <button key={item} type="button" aria-pressed={item===metric} onClick={()=>setMetric(item)}>{item}</button>)}
          </div>
        </div>
        <p className="compare-verdict" aria-live="polite">{statement}</p>
        <div key={String(history)} className="motion-content">
          {rows.map(({algo,series,value})=>(
            <article key={algo} className="compare-method" data-lead={value===lead}>
              <header>
                <AlgorithmMark algorithm={algo} />
                <h4>{ALGORITHMS[algo].title}</h4>
                {!history && <button type="button" onClick={()=>revisit(algo)} aria-label={`回看${ALGORITHMS[algo].title}演示`}>回看 <ArrowRightIcon /></button>}
              </header>
              <div className="compare-method__line">
                {!history && <Gantt compact showWindows={false} step={{...runs[algo].final, focus:[]}} inst={inst} />}
                <dl>
                  {fields.map((field,k)=><div key={field} data-metric={field===metric}>
                    <dt>{field}</dt><dd>{series[k]}{!history && !k && <small> / {inst.targets.length}</small>}</dd>
                  </div>)}
                </dl>
              </div>
              <div className="compare-method__bar" aria-hidden="true"><i style={{transform:`scaleX(${value/max})`}} /></div>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
