(function(root){
'use strict';
const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
class GestureEngine{
 constructor(){this.reset();}
 reset(){this.points=null;this.kind='none';this.since=0;this.origin=null;this.fired=false;this.lastAction=-Infinity;}
 update(input,now){
  if(!Array.isArray(input)||input.length!==21||input.some(p=>!p||!Number.isFinite(p.x)||!Number.isFinite(p.y))){this.reset();return {gesture:'No hand',action:null,hold:0};}
  this.points=input.map((p,i)=>this.points?{x:.4*p.x+.6*this.points[i].x,y:.4*p.y+.6*this.points[i].y}:{x:p.x,y:p.y});
  const p=this.points,palm=distance(p[0],p[9]);if(palm<.03){this.reset();return {gesture:'Move closer',action:null,hold:0};}
  const curled=[8,12,16,20].every((tip,i)=>distance(p[tip],p[0])<distance(p[[6,10,14,18][i]],p[0])*1.12);
  const pinch=distance(p[4],p[8])<palm*.35;
  const pointing=p[8].y<p[6].y-palm*.12&&[12,16,20].filter(t=>p[t].y>p[6].y).length>=2;
  const kind=curled?'fist':pinch?'pinch':pointing?'point':'none';
  if(kind!==this.kind){this.kind=kind;this.since=now;this.origin=p[0].y;this.fired=false;}
  let action=null;const held=now-this.since;
  if(kind==='fist'&&!this.fired&&held>=650){action='DND';this.fired=true;}
  else if((kind==='pinch'||kind==='point')&&held>=140&&now-this.lastAction>=130){const delta=(this.origin-p[0].y)/palm;if(Math.abs(delta)>.18){action=(kind==='pinch'?'VOLUME_':'SCROLL_')+(delta>0?'UP':'DOWN');this.origin=p[0].y;this.lastAction=now;}}
  return {gesture:{fist:'Closed fist',pinch:'Pinch',point:'Pointing',none:'Open / neutral'}[kind],action,hold:kind==='fist'?Math.min(1,held/650):0,points:p};
 }
}
function sample(kind,y=.68){const p=Array.from({length:21},()=>({x:.5,y:y-.12}));p[0]={x:.5,y};p[9]={x:.51,y:y-.24};p[4]={x:.24,y:y-.12};for(const [i,x]of [[5,.4],[9,.5],[13,.6],[17,.69]]){p[i]={x,y:y-.24};p[i+1]={x,y:y-.34};p[i+2]={x,y:y-.43};p[i+3]={x,y:y-.51};}if(kind==='pinch'){p[4]={...p[8],x:p[8].x-.02};}if(kind==='point'){for(const i of [12,16,20])p[i]={x:p[i].x,y:y-.16};}if(kind==='fist'){for(const i of [8,12,16,20])p[i]={x:p[i].x,y:y-.15};}return p;}
const api={GestureEngine,sample};if(typeof module!=='undefined')module.exports=api;else root.SnapLinkEngine=api;
})(typeof window==='undefined'?globalThis:window);
