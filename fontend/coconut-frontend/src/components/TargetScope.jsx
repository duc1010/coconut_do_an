import {useRef,useState} from "react";
export default function TargetScope({videoRef,regions,onChange}){
 const canvas=useRef(null),drag=useRef(null),[time,setTime]=useState(null),[error,setError]=useState("");
 function capture(mark){
   const v=videoRef.current,c=canvas.current;
   if(!v||!v.videoWidth||!Number.isFinite(v.duration)||v.duration<=0){setError("Load the video first");return;}
   v.pause();
   const target=mark==="start"?0:mark==="end"?Math.max(0,v.duration-.04):v.currentTime;
   function draw(){
     const scale=Math.min(1,800/v.videoWidth);c.width=Math.round(v.videoWidth*scale);c.height=Math.round(v.videoHeight*scale);
     c.getContext("2d").drawImage(v,0,0,c.width,c.height);
     setTime(mark==="start"?0:mark==="end"?1:Math.max(0,Math.min(1,v.currentTime/v.duration)));setError("");
   }
   if(Math.abs(v.currentTime-target)>.005){v.addEventListener("seeked",draw,{once:true});v.currentTime=target;}else draw();
 }
 function point(e){const r=e.currentTarget.getBoundingClientRect();return [Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))];}
 function begin(e){if(time===null)return;drag.current=point(e);e.currentTarget.setPointerCapture(e.pointerId);}
 function end(e){
   if(!drag.current||time===null)return;
   const [a,b]=drag.current,[c,d]=point(e);drag.current=null;
   const region={t:time,x:Math.min(a,c),y:Math.min(b,d),w:Math.abs(a-c),h:Math.abs(b-d)};
   if(region.w<.02||region.h<.02){setError("Draw a larger region");return;}
   const next=[...regions.filter(r=>Math.abs(r.t-time)>.00001),region].sort((a,b)=>a.t-b.t);onChange(next);
   const cv=canvas.current,ctx=cv.getContext("2d");ctx.drawImage(videoRef.current,0,0,cv.width,cv.height);ctx.strokeStyle="#36ef76";ctx.lineWidth=3;ctx.strokeRect(region.x*cv.width,region.y*cv.height,region.w*cv.width,region.h*cv.height);setError("");
 }
 return <section className="uav-settings"><h3>Target tree regions (required)</h3><p className="muted">Draw around only the fruit/flower area of the selected tree. Exclude ground and other trees. Capture start and end, plus intermediate views whenever the camera moves. Interpolated regions are approximate, not segmentation.</p><div className="cv-links"><button type="button" onClick={()=>capture("start")}>Capture start</button><button type="button" onClick={()=>capture("current")}>Capture current frame</button><button type="button" onClick={()=>capture("end")}>Capture end</button></div><canvas ref={canvas} style={{display:time===null?"none":"block",maxWidth:"100%",height:"auto",touchAction:"none",cursor:"crosshair"}} onPointerDown={begin} onPointerUp={end} onPointerCancel={()=>{drag.current=null}}/><p>{time===null?"Capture a frame, then drag a box.":"Draw target region at "+(time*100).toFixed(1)+"% of video."}</p>{regions.map((r,i)=><div key={r.t}>{(r.t*100).toFixed(1)}% · region {i+1} <button type="button" onClick={()=>onChange(regions.filter(q=>q.t!==r.t))}>Remove</button></div>)}{error&&<p role="alert">{error}</p>}</section>;
}
