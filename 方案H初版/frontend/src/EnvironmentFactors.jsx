import { useId } from "react";
import { CloudMoonIcon, CloudSunIcon, WindIcon, MoonStarsIcon, StarIcon } from "@phosphor-icons/react";

import { MotionReveal } from "./InterfaceMotion";

const factors = [
  ["weather_replay", "天气数据", "逐小时云量回放", CloudSunIcon],
  ["weather_aware", "天气感知规划", "晴空概率加权", WindIcon],
  ["moon", "月光影响", "限制最小月距", MoonStarsIcon],
  ["brightness", "目标亮度", "限制目标星等", StarIcon],
];

function Threshold({ label, min, max, step, value, disabled, update }) {
  const change = event => update(event.target.value);
  const position = Math.max(0, Math.min(1, (value-min)/(max-min)));
  return (
    <div className="environment-threshold">
      <label>{label}
        <input type="number" value={value} min={min} max={max} step={step} disabled={disabled} onChange={change} />
      </label>
      <input type="range" min={min} max={max} step={step} value={value} aria-label={label+"滑块"} disabled={disabled}
        onChange={change} style={{"--pos": (position * 100)+"%"}} />
    </div>
  );
}

function Switch({ label, checked, onChange, controls, disabled = false }) {
  return (
    <button className="environment-switch" type="button" role="switch" aria-label={label}
      aria-checked={checked} aria-controls={controls} disabled={disabled} onClick={() => onChange(!checked)}>
      <span className="environment-switch__track" aria-hidden="true"><span /></span>
      <span className="environment-switch__state" aria-hidden="true">{checked ? "已启用" : "未启用"}</span>
    </button>
  );
}

export function EnvironmentFactors({ value, onChange, supportsWeatherAware }) {
  const id = useId();
  function update(key, next) {
    onChange({ ...value, [key]: next });
  }
  return (
    <section className="environment-factors" aria-labelledby={`${id}-title`}>
      <div className="environment-factors__head">
        <h3 id={`${id}-title`} className="plan-config__section-title"><CloudMoonIcon aria-hidden="true" />环境因素</h3>
        <Switch label="环境因素" checked={value.enabled} controls={`${id}-options`}
          onChange={(enabled) => onChange({ ...value, enabled })} />
      </div>
      <MotionReveal className="environment-reveal" id={`${id}-options`} open={value.enabled} revealOnOpen>
        <fieldset className="environment-factors__options" disabled={!value.enabled} aria-label="环境因素选择">
          {factors.map(([key, title, caption, Icon]) => (
            <label key={key} className="environment-factors__option">
              <Icon size={24} weight="duotone" aria-hidden="true" />
              <span><span>{title}</span><small>{caption}</small></span>
              <input aria-label={title} type="checkbox" checked={value[key]} onChange={(event) => update(key, event.target.checked)} />
            </label>
          ))}
          <div className="environment-factors__values">
            <Threshold label="月距门限（度）" min={5} max={90} step={1} value={value.moon_sep_deg}
              disabled={!value.moon} update={v => update("moon_sep_deg", v)} />
            <Threshold label="极限星等" min={5} max={25} step={0.5} value={value.limiting_mag}
              disabled={!value.brightness} update={v => update("limiting_mag", v)} />
          </div>
          {value.weather_aware && !supportsWeatherAware &&
            <p className="form-hint">当前算法不支持天气感知规划。</p>}
        </fieldset>
      </MotionReveal>
    </section>
  );
}
