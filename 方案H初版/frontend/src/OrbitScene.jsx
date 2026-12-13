import { useEffect, useRef, useState } from "react";
import { CaretDownIcon } from "@phosphor-icons/react";
import { FullscreenToggle } from "./FullscreenToggle";
import { resolveOrbitQuality } from "./orbitQuality";
import "./OrbitScene.css";

const qualityKey = "obsplan.orbit.quality";
const sources = {
  2160: "/orbit/dawn-v2-2160.mp4",
  1080: "/orbit/dawn-v2-1080.mp4",
  648: "/orbit/dawn-v1-648.mp4",
};
function readQuality() {
  try {
    const value = localStorage.getItem(qualityKey);
    if (Object.hasOwn(sources, value)) return Number(value);
  } catch { /* Storage is optional. */ }
  return 0;
}
function suggestedQuality() {
  return resolveOrbitQuality(innerWidth, innerHeight, devicePixelRatio, navigator.connection?.saveData);
}
export function OrbitScene({ audio }) {
  const film = useRef(null);
  const still = useRef(null);
  const [preference, setPreference] = useState(readQuality);
  const [automatic, setAutomatic] = useState(suggestedQuality);
  const [ceiling, setCeiling] = useState(2160);
  const quality = Math.min(preference || automatic, ceiling);
  const unavailable = !quality;
  const poster = quality === 648 ? "/orbit/dawn-v1.webp" : "/orbit/dawn-v2.webp";
  function selectQuality(event) {
    const next = Number(event.target.value);
    try { localStorage.setItem(qualityKey, String(next)); } catch { /* Keep this selection for the session. */ }
    setPreference(next);
    setCeiling(2160);
  }
  useEffect(() => {
    let timer;
    function update() {
      clearTimeout(timer);
      timer = setTimeout(() => setAutomatic(suggestedQuality()), 350);
    }
    window.addEventListener("resize", update);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("resize", update);
    };
  }, []);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    const element = film.current;
    let active = true;
    let timer;
    function clearPending() {
      clearTimeout(timer);
      document.removeEventListener("click", playWhenVisible, true);
      document.removeEventListener("keydown", playWhenVisible, true);
    }
    const onWait = () => {
      clearTimeout(timer);
      if (!preference && quality > 648 && !document.hidden)
        timer = setTimeout(() => setCeiling(quality === 2160 ? 1080 : 648), 4000);
    };
    element.addEventListener("playing", clearPending);
    element.addEventListener("waiting", onWait);
    function playWhenVisible() {
      clearPending();
      if (document.hidden || unavailable) {
        element.pause();
        return;
      }
      if (element.getAttribute("src") !== sources[quality]) {
        const time = element.currentTime;
        // Keep the current frame over the poster during a quality change.
        const frame = still.current;
        if (element.readyState >= 2 && element.videoWidth) {
          frame.width = Math.min(element.videoWidth, 2560);
          frame.height = frame.width * 9 / 16;
          frame.getContext("2d")?.drawImage(element, 0, 0, frame.width, frame.height);
        }
        setLoaded(false);
        element.src = sources[quality];
        if (time > 0) element.currentTime = time;
        onWait();
      }
      element.play().catch(error => {
        // Some browsers require a user gesture even for a muted background.
        if (!active || document.hidden || error.name !== "NotAllowedError") return;
        clearTimeout(timer);
        document.addEventListener("click", playWhenVisible, true);
        document.addEventListener("keydown", playWhenVisible, true);
      });
    }
    playWhenVisible();
    document.addEventListener("visibilitychange", playWhenVisible);
    return () => {
      active = false;
      clearPending();
      element.removeEventListener("playing", clearPending);
      element.removeEventListener("waiting", onWait);
      element.pause();
      document.removeEventListener("visibilitychange", playWhenVisible);
    };
  }, [unavailable, quality, preference]);

  useEffect(() => {
    if (!loaded || !still.current.width) return;
    // A reduced-motion browser skips the transitionend event.
    const expiry = setTimeout(() => { if (still.current) still.current.width = 0; }, 500);
    return () => clearTimeout(expiry);
  }, [loaded]);

  return (
    <>
      <div className="orbit-scene" aria-hidden="true">
        <div className="orbit-frame">
          <img alt="" src={poster} fetchPriority="high" />
          <canvas ref={still} width="0" height="0" />
          <video ref={film} autoPlay muted loop playsInline disablePictureInPicture
            data-ready={loaded && !unavailable} onPlaying={() => setLoaded(true)}
            onTransitionEnd={() => { if (loaded) still.current.width = 0; }}
            onError={() => setCeiling(quality === 2160 ? 1080 : quality === 1080 ? 648 : 0)} />
        </div>
      </div>
      <div className="orbit-tools" role="group" aria-label="首页视听设置">
        <label className="orbit-quality" title="背景画质">
          <span aria-hidden="true">{quality === 2160 ? "4K" : quality ? quality + "p" : "静态"}</span>
          <CaretDownIcon size={12} aria-hidden="true" />
          <select aria-label="背景画质" value={preference} onChange={selectQuality}>
            <option value="0">自动</option>
            <option value="2160">4K 超清</option>
            <option value="1080">1080p 高清</option>
            <option value="648">648p 流畅</option>
          </select>
        </label>
        <SoundToggle audio={audio} />
        <FullscreenToggle showLabel />
      </div>
    </>
  );
}

export function SoundToggle({ audio }) {
  return audio.supported && <button type="button" role="switch" aria-checked={audio.enabled}
          data-muted-control="" aria-label="按钮音效" title={audio.enabled ? "关闭按钮音效" : "开启按钮音效"}
          className="orbit-sound" onClick={audio.toggle}>
          <span aria-hidden="true" className="sound-bars">
            {[7,15,22,12,17,8].map((h,i) => <i key={i} style={{ height: h, animationDelay: `-${i * .27}s` }}/>)}
          </span>
          <span>音效</span>
        </button>;
}
