import json

import numpy as np
from PIL import Image

import lightbox.cli as cli
from lightbox.model import Project


def make_project(tmp_path, layers=3):
    image_path=tmp_path/"source.png"
    Image.fromarray(np.full((12,16,3),128,np.uint8)).save(image_path)
    project=Project.from_image(image_path,size=None,layer_count=layers)
    project_path=tmp_path/"project.hbox";project.save(project_path)
    return project_path


def run_cli(capsys, *arguments):
    assert cli.main(list(map(str,arguments)))==0
    return json.loads(capsys.readouterr().out)


def test_project_cli_adds_sources_and_manages_layers(tmp_path,capsys):
    path=make_project(tmp_path)
    second=tmp_path/"second.png";Image.fromarray(np.full((8,8,3),220,np.uint8)).save(second)
    run_cli(capsys,"project-edit",path,"add-source","--image",second)
    run_cli(capsys,"project-edit",path,"add-layer","--source",2)
    run_cli(capsys,"project-edit",path,"move-layer","--layer",4,"--other",2)
    run_cli(capsys,"project-edit",path,"link-layer","--layer",1,"--state","on")
    info=run_cli(capsys,"project-info",path)
    assert [source["name"] for source in info["sources"]]==["source.png","second.png"]
    assert len(info["layers"])==4
    assert info["layers"][1]["source"]==2
    assert info["layers"][0]["linked_to_next"]
    assert info["physical_layers"]==3


def test_project_cli_sets_material_project_and_transform_values(tmp_path,capsys):
    path=make_project(tmp_path)
    run_cli(capsys,"project-edit",path,"set-layer","--layer",2,"--mode","lithophane","--minimum",.6,"--maximum",2.4,"--attenuation",1.2,"--gamma",.8,"--state","off")
    run_cli(capsys,"project-edit",path,"transform-layer","--layer",2,"--x",3,"--y",-2,"--scale-x",.75,"--scale-y",1.25,"--rotation",15)
    run_cli(capsys,"project-edit",path,"set-project","--width",150,"--mesh-resolution",.25,"--structure","backing","--frame-width",2)
    project=Project.load(path);layer=project.layers[1]
    assert layer.mode.value=="lithophane" and not layer.enabled
    assert (layer.material.minimum_mm,layer.material.maximum_mm,layer.material.attenuation_per_mm,layer.material.gamma)==(.6,2.4,1.2,.8)
    assert (layer.offset_x,layer.offset_y,layer.output_scale_x,layer.output_scale_y,layer.rotation_degrees)==(3,-2,.75,1.25,15)
    assert (project.width_mm,project.mesh_resolution_mm,project.structure_mode,project.frame_width_mm)==(150,.25,"backing",2)


def test_project_cli_supports_mask_composition_and_cropping(tmp_path,capsys):
    path=make_project(tmp_path)
    run_cli(capsys,"project-edit",path,"clear-mask","--layer",1)
    run_cli(capsys,"project-edit",path,"full-mask","--layer",1)
    run_cli(capsys,"project-edit",path,"subtract-mask","--layer",1,"--other",2)
    project=Project.load(path)
    assert np.count_nonzero(project.output_mask(0))<project.image.shape[0]*project.image.shape[1]
    before=project.layers[0].output_scale_x
    run_cli(capsys,"project-edit",path,"crop-source","--source",1,"--crop",2,2,14,10)
    assert Project.load(path).layers[0].output_scale_x<before


def test_project_cli_exports_existing_project_at_exact_dimensions(tmp_path,capsys):
    path=make_project(tmp_path,2);output=tmp_path/"export"
    result=run_cli(capsys,"project-export",path,"--output",output,"--dimensions",40,30,2)
    assert len(result["exports"])==2
    assert all((output/f"layer_{index}.stl").exists() for index in (1,2))
    assert (output/"project.hbox").exists()


def test_project_cli_segments_a_source_and_auto_assigns_layers(tmp_path,capsys,monkeypatch):
    path=make_project(tmp_path)
    class FakeAI:
        def __init__(self,**_kwargs):pass
        def decompose(self,image,_layer_count,_progress,_points):
            depth=np.tile(np.linspace(0,1,image.shape[1],dtype=np.float32),(image.shape[0],1))
            left=np.zeros(image.shape[:2],bool);left[:,:8]=True
            right=~left
            return depth,[left,right]
    monkeypatch.setattr("lightbox.ai.LocalAI",FakeAI)
    segmented=run_cli(capsys,"project-edit",path,"segment-source","--source",1,"--segmentation-quality","fast")
    assert segmented["segments"]==2
    assigned=run_cli(capsys,"project-edit",path,"auto-assign","--source",1,"--depth-separation",1.5)
    project=Project.load(path)
    assert assigned["layers_assigned"]==3
    assert project.depth_map is not None and len(project.segment_masks)==2
    assert any(layer.mask.any() for layer in project.layers)
