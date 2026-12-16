"""Offline, standalone HTML inspection of one recorded or exported demonstration."""

import base64
import json

import cv2
import h5py
import numpy as np

from .portable.piper_contract import MOTOR_LAYOUTS, RGB, check_series, read_json, vectors

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Piper trajectory</title>
<style>
body{background:#111b27;color:#edf4fc;font:16px system-ui;margin:auto;max-width:1100px;padding:24px}
main{display:flex;gap:25px;flex-wrap:wrap}section{flex:1;min-width:300px}img,canvas,input{width:100%}
button{padding:7px 20px}output{font:14px monospace;display:block;margin:12px 0}
</style>
<h2>Piper · cam_head · episode <span id="ep"></span></h2>
<main><section><img id="rgb" alt="primary RGB"><input id="slider" type="range" min="0" value="0">
<button id="toggle">Play</button><output id="status"></output></section>
<section><span style="color:#79d6ee">State</span> · <span style="color:#ffb663">Action</span>
 &nbsp; Joint angles in rad · gripper <span id="unit"></span>
<canvas width="620" id="plot"></canvas></section></main>
<script>
const {frames,s,a,t,names,ep,fps}=DATA;
const gripperUnit=GRIP_UNIT;
const byId=(id)=>document.getElementById(id);
const slider=byId('slider'), ctx=byId('plot').getContext('2d');
byId('unit').textContent=gripperUnit;
byId('ep').textContent=(ep+1)+' (index '+ep+')';
slider.max=s.length-1;
ctx.canvas.height=86*names.length+8;
function show(){
 const i=Number(slider.value);
 byId('rgb').src='data:image/jpeg;base64,'+frames[i];
 const error=i===s.length-1?'n/a':Math.max(...a[i].map((x,j)=>Math.abs(x-s[i+1][j]))).toExponential(2);
 byId('status').textContent='Frame '+i+' / '+slider.max+' · '+t[i].toFixed(3)+' s · max |a[t] − q[t+1]| '+error;
 ctx.clearRect(0,0,620,ctx.canvas.height);
 const x=k=>10+k*600/(s.length-1);
 names.forEach((name,j)=>{
   const y=86*j, all=s.concat(a).map(v=>v[j]);
   const lo=Math.min(...all), hi=Math.max(...all);
   ctx.fillStyle='#eee';ctx.font='16px monospace';
   ctx.fillText(name+'    '+s[i][j].toFixed(4)+'  /  '+a[i][j].toFixed(4),10,y+20);
   [s,a].forEach((rows,index)=>{
      ctx.beginPath(); ctx.strokeStyle=index?'#ffb663':'#79d6ee';
      rows.forEach((v,k)=>ctx.lineTo(x(k),y+78-46*(v[j]-lo)/(hi-lo||1)));
      ctx.stroke();
   });
 });
 ctx.fillStyle='#ffffffa0';ctx.fillRect(x(i),0,1,ctx.canvas.height);
}
let timer;
slider.oninput=show;
byId('toggle').onclick=function(){
 if(timer){clearInterval(timer);timer=null;this.textContent='Play';return}
 this.textContent='Pause';timer=setInterval(()=>{slider.value=(Number(slider.value)+1)%s.length;show()},1000/fps);
};
show();
</script></html>"""


def _check_output(root, output):
    if output.resolve().is_relative_to(root.resolve()) or output.suffix != ".html":
        raise ValueError("Choose an .html file outside the dataset")


def render_recording(root, episode, output, *, expected_count):
    """Read one finalized LeRobot episode without opening a writer or converting the batch."""
    from .reader import PiperReader

    _check_output(root, output)
    reader = PiperReader(root, "primary")
    if len(reader.episodes) != expected_count or not 0 <= episode < expected_count:
        raise ValueError("磁盘条数与当前批次不一致，或示范序号超出范围")
    row = reader.episodes[episode]
    state, action, times, _ = reader.read(row)
    _write_html(
        output,
        episode,
        reader.motor_names,
        state,
        action,
        times,
        reader.fps,
        reader.images(row, times),
        reader.gripper_unit,
    )


def render(root, episode, output):
    _check_output(root, output)
    names = MOTOR_LAYOUTS[read_json(root / "meta/dataset_info.json")["source_robot"]]
    with h5py.File(root / f"data/episode{episode:06d}.hdf5", "r") as f:
        s, a = (vectors(f, group)[:, : len(names)] for group in ("state", "action"))
        times = f["additional_info/timestamp"][:]
        fps = float(f["additional_info/fps"][()])
        unit = f.attrs.get("gripper_unit", "binary")
        check_series(s, a, times, fps, unit)
        _write_html(output, episode, names, s, a, times, fps, f[RGB], unit)


def _write_html(output, episode, names, state, action, times, fps, frames, unit):
    data = {
        "s": state.tolist(),
        "a": action.tolist(),
        "t": times.tolist(),
        "fps": fps,
        "names": names,
        "ep": episode,
    }
    # Stream the JPEGs so previewing a long take does not allocate multiple copies of the video.
    before, after = PAGE.replace("GRIP_UNIT", json.dumps("mm" if unit == "mm" else "0/1")).split("=DATA;")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        try:
            handle.write(before + "=" + json.dumps(data, allow_nan=False)[:-1] + ',"frames":[')
            count = 0
            for rgb in frames:
                ok, jpg = cv2.imencode(".jpg", np.ascontiguousarray(rgb[:, :, ::-1]))
                if not ok:
                    raise ValueError("Preview encoding failed")
                if count:
                    handle.write(",")
                handle.write('"' + base64.b64encode(jpg).decode("ascii") + '"')
                count += 1
            if count != len(times):
                raise ValueError("Video/state length mismatch")
            handle.write("]};" + after)
        except Exception:
            handle.close()
            output.unlink(missing_ok=True)
            raise
