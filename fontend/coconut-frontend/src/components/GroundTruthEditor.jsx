import {useEffect,useState} from "react";
import {annotations,saveAnnotations} from "../services/api.js";
const labels=["coconut_object","coconut_flower","mature_coconut","young_coconut"];
export default function GroundTruthEditor({id,frame,image}){
 const [boxes,setBoxes]=useState([]),[selected,setSelected]=useState(-1),[draft,setDraft]=useState(null),[label,setLabel]=useState("coconut_object"),[msg,setMsg]=useState("Loading…"),[ready,setReady]=useState(false);
 useEffect(()=>{let dead=false;annotations(id,frame).then(d=>{if(!dead){setBoxes(d.boxes);setMsg("Source: "+d.source);setReady(true)}}).catch(e=>{if(!dead)setMsg(e.message)});return()=>{dead=true}},[id,frame]);
 function point(e){const r=e.currentTarget.getBoundingClientRect();return{x:Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),y:Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))}}
 function down(e){if(!ready||e.button!==0)return;e.currentTarget.setPointerCapture(e.pointerId);const p=point(e);setDraft({start:p,end:p});setSelected(-1)}
 function move(e){if(draft)setDraft({...draft,end:point(e)})}
 function rect(d){return{x:Math.min(d.start.x,d.end.x),y:Math.min(d.start.y,d.end.y),width:Math.abs(d.start.x-d.end.x),height:Math.abs(d.start.y-d.end.y)}}
 function up(e){if(!draft)return;const b=rect({...draft,end:point(e)});if(b.width>.003&&b.height>.003)setBoxes(old=>[...old,{...b,label,global_id:null}]);setDraft(null)}
 function edit(k,v){setBoxes(old=>old.map((b,i)=>i===selected?{...b,[k]:v}:b))}
 async function save(){try{await saveAnnotations(id,{frame,boxes});setMsg("Human annotation saved. Original prediction unchanged.")}catch(e){setMsg(e.message)}}
 function download(){const txt=boxes.map(b=>[0,b.x+b.width/2,b.y+b.height/2,b.width,b.height].map((v,i)=>i?v.toFixed(6):v).join(" ")).join("\n");const u=URL.createObjectURL(new Blob([txt],{type:"text/plain"}));const a=document.createElement("a");a.href=u;a.download="frame_"+frame+".txt";a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)}
 return <div className="cv-editor"><h3>Edit Ground Truth</h3><p className="muted">Drag on the image to add a box. Select an existing box to change geometry or label. Corrections are stored separately from predictions.</p>
 <label>New box class <select value={label} onChange={e=>setLabel(e.target.value)}>{labels.map(x=><option key={x}>{x}</option>)}</select></label>
 <div className="cv-canvas"><img src={image} alt="Original frame for annotation" draggable="false"/><svg viewBox="0 0 1000 1000" preserveAspectRatio="none" onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={()=>setDraft(null)}>
 {boxes.map((b,i)=><rect key={i} x={b.x*1000} y={b.y*1000} width={b.width*1000} height={b.height*1000} fill="transparent" stroke={selected===i?"#ffce45":"#38ed75"} strokeWidth="2" vectorEffect="non-scaling-stroke" onPointerDown={e=>{e.stopPropagation();setSelected(i)}}/>)}{draft&&(()=>{const b=rect(draft);return <rect x={b.x*1000} y={b.y*1000} width={b.width*1000} height={b.height*1000} fill="none" stroke="#ffce45" strokeWidth="2" vectorEffect="non-scaling-stroke"/>})()}</svg></div>
 <select value={selected} onChange={e=>setSelected(+e.target.value)}><option value="-1">Select box</option>{boxes.map((b,i)=><option key={i} value={i}>{i+1}: {b.label} {b.global_id||""}</option>)}</select>
 {selected>=0&&boxes[selected]&&<div className="cv-box-controls"><select value={boxes[selected].label} onChange={e=>edit("label",e.target.value)}>{labels.map(x=><option key={x}>{x}</option>)}</select>{["x","y","width","height"].map(k=><label key={k}>{k}<input type="number" min="0" max="1" step=".005" value={boxes[selected][k]} onChange={e=>edit(k,+e.target.value)}/></label>)}<button onClick={()=>{setBoxes(old=>old.filter((_,i)=>i!==selected));setSelected(-1)}}>Delete box</button></div>}
 <div className="cv-links"><button disabled={!ready} onClick={save}>Save Ground Truth</button><button disabled={!ready} onClick={download}>Export YOLO (one detection class)</button></div><p role="status">{msg}</p></div>
}
