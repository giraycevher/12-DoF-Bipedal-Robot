# assets

`meshes/` holds one STL per CAD part, in the frame of the MuJoCo body it is
attached to, in metres. They are written by `cad/build_cad.py`;
`robot_walk.xml` declares `meshdir="assets/meshes"`. Do not edit them by hand:
change `cad/params.py` or `cad/build_cad.py` and rebuild (see `cad/README.md`).
