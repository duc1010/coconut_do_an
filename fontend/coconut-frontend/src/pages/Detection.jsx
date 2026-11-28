import {useEffect,useState,useRef} from "react";
import {useSearchParams} from "react-router-dom";
import {start,job,results,modelProfile} from "../services/api.js";
import TargetScope from "../components/TargetScope.jsx";
import ModelInfo from "../components/ModelInfo.jsx";
import DetectionResult from "../components/DetectionResult.jsx";
import {CloudUpload,Film,Activity} from "lucide-react";
const stages=["starting","model_fingerprinting","frame_extraction","detection_tracking","bbox_smoothing","crop_selection","classification","local_voting","global_reid","bunch_context","global_id_images","render_video","browser_encoding","completed"];
export default function Detection(){
 const videoRef=useRef(null),[regions,setRegions]=useState([]);
 const [params,setParams]=useSearchParams(),id=params.get("job");
 const [profile,setProfile]=useState(null),[profileError,setProfileError]=useState("");
 useEffect(()=>{let live=true;modelProfile().then(x=>{if(live){setProfile(x);setConfidence(x.profile.detection.confidence);setContext(x.profile.bunch_context.enabled)}}).catch(e=>{if(live)setProfileError(e.message)});return()=>{live=false}},[]);
 const [file,setFile]=useState(null),[preview,setPreview]=useState(""),[confidence,setConfidence]=useState(.25),[context,setContext]=useState(true),[current,setCurrent]=useState(null),[data,setData]=useState(null),[error,setError]=useState(""),[busy,setBusy]=useState(false);
 useEffect(()=>{if(!file){setPreview("");return;}const u=URL.createObjectURL(file);setPreview(u);return()=>URL.revokeObjectURL(u)},[file]);
 useEffect(()=>{setData(null);setCurrent(null);setError("");if(!id)return;let dead=false,timer;
 async function poll(){try{const j=await job(id);if(dead)return;setCurrent(j);setError("");if(j.status==="completed"){const d=await results(id);if(!dead)setData(d);}else if(j.status!=="failed")timer=setTimeout(poll,1200);}catch(e){if(!dead){setError(e.message);timer=setTimeout(poll,4000);}}}poll();return()=>{dead=true;clearTimeout(timer)}},[id]);
 function select(f){if(!f)return;if(!f.name.toLowerCase().endsWith(".mp4")||f.size>500*1024*1024){setError("Select an MP4 file up to 500 MB.");return;}setError("");setRegions([]);setFile(f);}
 async function submit(){if(!file||busy)return;setBusy(true);setError("");try{const j=await start(file,confidence,context,profile?.profile_sha256,profile?.profile.pipeline.version==="V4"?regions:undefined);setParams({job:j.id});}catch(e){setError(e.message)}finally{setBusy(false)}}
 const scopeRequired=profile?.profile.pipeline.version==="V4";
 const scopeReady=!scopeRequired||(regions.length>=2&&regions[0].t===0&&regions.at(-1).t===1);
 const active=current&&["running","queued"].includes(current.status);
 const step=current?stages.indexOf(current.stage):-1;
 return <div className="uav-page"><div className="uav-page-heading"><div><div className="eyebrow">COCONUTVISION / AI WORKSPACE</div><h1>UAV Video Analysis</h1><p className="muted">Upload a recorded MP4 for offline batch analysis. Results appear after processing completes; no real-time inference.</p></div><span className="uav-result-badge">{profile?profile.profile.pipeline.version+" · "+profile.profile.detection.image_size+" / "+profile.profile.classification.image_size:"Model profile unavailable"}</span></div>
 <div className="uav-workspace"><section className="uav-panel"><div className="uav-panel-heading"><div><h2>Input video</h2><p>MP4 · max 500 MB by default</p></div><Film/></div>
 <label className="uav-dropzone cv-upload" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();select(e.dataTransfer.files[0])}}><CloudUpload size={32}/><strong>{file?file.name:"Choose or drop an MP4 video"}</strong><input type="file" accept=".mp4,video/mp4" onChange={e=>select(e.target.files[0])}/></label>
 {preview&&<video ref={videoRef} className="cv-video" src={preview} controls preload="metadata"/>}
 {preview&&scopeRequired&&<TargetScope key={preview} videoRef={videoRef} regions={regions} onChange={setRegions}/>}
 <div className="uav-settings"><label>Detection confidence: {confidence.toFixed(2)}<input className="uav-range" type="range" min=".05" max=".95" step=".05" value={confidence} onChange={e=>setConfidence(+e.target.value)}/></label>
 <label className="cv-check"><input type="checkbox" checked={context} onChange={e=>setContext(e.target.checked)}/> Bunch-context support (experimental)</label><p className="muted">Global Re-ID threshold: {profile?.profile.reid.similarity_threshold??"—"}. Similarity is not identity probability.</p></div>
 <button className="uav-primary-button" disabled={!file||busy||active||!profile||!scopeReady} onClick={submit}>{busy?"Uploading…":"Start analysis"}</button>
 {id&&<button className="uav-secondary-button" onClick={()=>{setParams({});setFile(null);setRegions([])}}>New analysis</button>}
 {profileError&&<p role="alert" className="uav-error">{profileError}</p>}
 {profile&&<p className="muted">New jobs use {profile.profile.pipeline.revision} · {profile.profile.detection.model} / {profile.profile.classification.model}</p>}
 {error&&<p role="alert" className="uav-error">{error}</p>}</section>
 <section className="uav-panel"><div className="uav-panel-heading"><div><h2>Processing status</h2><p>Jobs run independently of the browser.</p></div><Activity/></div>
 {current?<><strong>{current.filename}</strong><ModelInfo model={current.model}/><p className="cv-status">{current.status} · {current.stage.replaceAll("_"," ")}</p>{current.status==="failed"&&<p className="uav-error">{current.error}</p>}
 <div className="cv-stages">{stages.slice(1,-1).filter(s=>current.bunch_context||s!=="bunch_context").map(s=><div key={s} className={current.status==="completed"||stages.indexOf(s)<step?"done":s===current.stage?"active":""}>{current.status==="completed"||stages.indexOf(s)<step?"✓":s===current.stage?"●":"○"} {s.replaceAll("_"," ")}</div>)}</div></>:<p className="muted">Upload a video to create a real analysis job.</p>}
 <p className="muted">Stage indicators show execution order, not a measured percentage.</p></section></div>
 {data&&current?.status==="completed"&&<DetectionResult id={id} data={data}/>}</div>
}
