"""Local Streamlit interface for the v6 fragment reconstructor."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import hashlib

import cv2
import numpy as np
import streamlit as st

from backend.reconstruction import run, MODEL, EXAMPLE
from backend.validation import decode_png
from backend.photo_library import gallery, save_set, decode_photo


def checker_preview(data, limit=720):
    image = decode_png(data)
    scale = min(1, limit / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, (max(1, round(image.shape[1]*scale)),
                                   max(1, round(image.shape[0]*scale))), interpolation=cv2.INTER_AREA)
    y, x = np.ogrid[:image.shape[0], :image.shape[1]]
    background = np.where((x//10 + y//10) % 2, 210, 241)[:, :, None]
    alpha = image[:, :, 3:4] / 255
    return (image[:, :, 2::-1] * alpha + background * (1-alpha)).astype(np.uint8)


def reconstruct(fragments):
    with TemporaryDirectory(prefix="fragment-reconstruction-") as tmp:
        source = Path(tmp) / "input"
        source.mkdir()
        destination = Path(tmp) / "output"
        indexed = {}
        for index, (name, data) in enumerate(fragments):
            filename = f"{index:03}.png"
            (source / filename).write_bytes(data)
            indexed[filename] = (name, data)
        run(source, destination, MODEL, "cpu")
        result = destination / "soft"
        groups = json.loads((result / "groups.json").read_text(encoding="utf8"))
        outputs, pending = [], []
        for group in groups:
            if group["reason"] == "accepted":
                filename = f"group_{group['group']:03}.png"
                data = (result / filename).read_bytes()
                decode_png(data)
                outputs.append((group, filename, data))
            else:
                pending.extend((indexed[name], group["reason"]) for name in group["poses"])
        merges = result / "merges.json"
        return {"outputs": outputs, "pending": pending,
                "merges": json.loads(merges.read_text(encoding="utf8")) if merges.exists() else [],
                "names": [name for name, _ in fragments]}


def thumbnails(items):
    for start in range(0, len(items), 6):
        for slot, (name, data) in zip(st.columns(6), items[start:start+6]):
            slot.image(checker_preview(data, 180), caption=name, width="stretch")


def show_result(result):
    outputs = result["outputs"]
    st.header(f"重建结果 · {len(outputs)} 幅")
    if not outputs:
        st.warning("没有组通过输出条件。可在下方查看待定碎片。")
    if outputs:
        columns = st.columns(min(2, len(outputs)))
        for index, (group, filename, data) in enumerate(outputs):
            with columns[index % len(columns)]:
                st.subheader(f"第 {index+1} 幅 · {len(group['poses'])} 片")
                if group["coverage"] is None:
                    st.caption("局部重建，完整度未知")
                else:
                    st.caption(f"估计覆盖率 {group['coverage']:.0%}")
                st.image(checker_preview(data), width="stretch")
                with st.expander("实际使用的碎片"):
                    st.write("、".join(result["names"][int(Path(name).stem)] for name in group["poses"]))
                st.download_button(f"下载第 {index+1} 幅 PNG", data, filename,
                                   mime="image/png", key=f"download-{index}", on_click="ignore")
    if result["pending"]:
        st.header(f"待定碎片 · {len(result['pending'])} 片")
        reasons = {"too few pieces": "片数不足", "weak seam support": "接缝证据不足",
                   "insufficient estimated coverage": "估计覆盖率不足"}
        thumbnails([(f"{name} · {reasons.get(reason, reason)}", data)
                    for (name, data), reason in result["pending"]])
    if result["merges"]:
        with st.expander("接缝过程"):
            st.caption("碎片编号从 0 开始，按本次输入顺序排列。")
            st.table([{"编号": i, "文件": name} for i, name in enumerate(result["names"])])
            st.dataframe([{
                "桥接碎片": " ↔ ".join(map(str, m["bridge"])),
                "支持碎片对": ", ".join(f"{i} ↔ {j}" for i, j in m["support"]),
                "接缝分数": m.get("cnn"), "竞争分差": m.get("margin"),
                "接触长度": m.get("contact"), "拟合误差": m.get("fit_error")
            } for m in result["merges"]], hide_index=True)



def photos():
    image = st.file_uploader("上传照片", type=["jpg", "jpeg", "png"])
    count = st.radio("切片数量", [12, 20], horizontal=True)
    if image is not None:
        try:
            st.image(decode_photo(image.getvalue())[:, :, ::-1], width=420)
            if st.button("切片并保存", type="primary"):
                with st.spinner("正在生成碎片…"):
                    saved = save_set(image.name, image.getvalue(), count)
                st.session_state["saved_set"] = saved
                st.success(f"已保存 {count} 片")
        except Exception as failure:
            st.error(f"切片失败：{failure}")
    sets = gallery()
    if sets:
        names = list(sets)
        saved = st.session_state.get("saved_set")
        selected = st.selectbox("打开已保存切片", names,
                                index=names.index(saved) if saved in names else 0,
                                key=f"open-set-{saved}")
        path, meta = sets[selected]
        st.caption(f"{meta['count']} 片 · 种子 {meta['seed']}")
        thumbnails([(f, (path/"fragments"/f).read_bytes()) for f in meta["files"]])


def workspace():
    basket = st.session_state.setdefault("basket", {})
    sets = gallery()
    catalog = {"内置碎片图库": [(p.name,p) for p in sorted(EXAMPLE.glob("*.png"))]}
    for name,(path,meta) in sets.items():
        catalog[name] = [(f,path/"fragments"/f) for f in meta["files"]]
    source = st.selectbox("碎片图库", list(catalog))
    entries = catalog[source]
    buttons = st.columns(2)
    keys = [f"pick:{source}:{name}" for name,_ in entries]
    if buttons[0].button("全选"):
        for key in keys:
            st.session_state[key] = True
    if buttons[1].button("取消选择"):
        for key in keys:
            st.session_state[key] = False
    picked = []
    for start in range(0,len(entries),6):
        for index, (column, (name,path)) in enumerate(zip(st.columns(6),entries[start:start+6]),start):
            data = path.read_bytes()
            column.image(checker_preview(data,180),width="stretch")
            if column.checkbox(name,key=keys[index]):
                picked.append((f"{source}/{name}",data))
    if st.button("加入工作台",key=f"add-{source}"):
        add_to_basket(basket,picked)
    uploads = st.file_uploader("直接上传 RGBA PNG", type=["png"],accept_multiple_files=True)
    if uploads and st.button("加入上传碎片"):
        try:
            add_to_basket(basket,[(u.name,u.getvalue()) for u in uploads])
        except (ValueError,cv2.error) as error:
            st.error(str(error))
    st.subheader(f"当前选入 · {len(basket)} 片")
    for start in range(0,len(basket),6):
        for col,(key,(name,data)) in zip(st.columns(6),list(basket.items())[start:start+6]):
            col.image(checker_preview(data,180),caption=name,width="stretch")
            if col.button("移除",key="remove-"+key):
                del basket[key]
                st.rerun()
    return list(basket.values())


def add_to_basket(basket, fragments):
    validated = {}
    for name,data in fragments:
        try:
            decode_png(data)
        except (ValueError,cv2.error) as failure:
            raise ValueError(f"{name}：{failure}") from failure
        validated.setdefault(hashlib.sha256(data).hexdigest(),(name,data))
    for key,fragment in validated.items():
        basket.setdefault(key,fragment)


def main():
    st.set_page_config(page_title="数字碎片考古",layout="wide")
    st.title("数字碎片考古")
    page = st.radio("工作区",["混拼工作台","照片切片"],horizontal=True)
    if page == "照片切片":
        photos()
        return
    mode = st.radio("输入方式",["载入示例","混拼选择"],horizontal=True)
    fragments = []
    error = None
    try:
        if mode == "载入示例":
            fragments = [(p.name,p.read_bytes()) for p in sorted(EXAMPLE.glob("*.png"))]
            if fragments:
                st.subheader(f"输入碎片 · {len(fragments)} 片")
                thumbnails(fragments)
        else:
            fragments = workspace()
    except (OSError, ValueError, cv2.error) as failure:
        error = str(failure)
        st.error(error)
    if not fragments and not error:
        st.info("当前没有输入碎片。请选择图库碎片或上传 PNG。")
    if not MODEL.is_file():
        st.error(f"模型权重缺失：{MODEL}")
    if st.button("开始重建",type="primary",disabled=bool(error or not fragments or not MODEL.is_file())):
        try:
            with st.spinner("正在匹配轮廓并拼装碎片…"):
                st.session_state.result = reconstruct(fragments)
            st.success("重建完成")
        except Exception as failure:
            st.error(f"重建失败：{failure}")
    if "result" in st.session_state:
        st.caption("最近一次完成的重建")
        show_result(st.session_state.result)
