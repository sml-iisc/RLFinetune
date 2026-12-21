# Source me: paths used by the scripts. Set these for your machine.
: "${ROOT:?data root: holds sim/<suite> stores and siglip_cache/text_cache.npz}"
: "${TEACHER:?frozen teacher checkpoint (vit120k_h32 model_0020000.pt)}"
: "${DEMOS:?directory of the LIBERO-90 <task>_demo.hdf5 files (demo initial states)}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
