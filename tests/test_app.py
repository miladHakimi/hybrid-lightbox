import ast
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


def test_main_window_has_no_light_path_optimizer():
    source = (Path(__file__).parents[1] / "src/lightbox/app.py").read_text()
    assert "optimize light paths" not in source.lower()
    assert "optimize_rear_openings" not in source


def test_main_window_has_no_pin_object_to_layer_feature():
    source = (Path(__file__).parents[1] / "src/lightbox/app.py").read_text()
    tree = ast.parse(source)
    main_window = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MainWindow"
    )
    method_names = {
        node.name for node in main_window.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    attributes = {
        node.attr for node in ast.walk(main_window)
        if isinstance(node, ast.Attribute)
    }

    assert "Pin object to layer" not in source
    assert "pin_object" not in method_names
    assert {"pin_button", "pinning", "ai_points"}.isdisjoint(attributes)


def test_main_window_has_no_structure_validation_feature():
    source = (Path(__file__).parents[1] / "src/lightbox/app.py").read_text()
    tree = ast.parse(source)
    main_window = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MainWindow"
    )
    method_names = {
        node.name for node in main_window.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    attributes = {
        node.attr for node in ast.walk(main_window)
        if isinstance(node, ast.Attribute)
    }

    assert "Validate structure" not in source
    assert "Structural validation" not in source
    assert "run_validate" not in method_names
    assert "validate" not in attributes


def test_layer_settings_ui_has_apply_all_checkbox_and_layer_title():
    source = (Path(__file__).parents[1] / "src/lightbox/app.py").read_text()
    assert "▸  Layer settings" in source
    assert 'QCheckBox("Apply settings to all layers")' in source
    assert "self.apply_settings_to_all.setChecked(True)" in source
    assert "ALL LAYER SETTINGS" not in source


def test_brush_and_pen_size_control_updates_canvas_cursor_circle():
    source = (Path(__file__).parents[1] / "src/lightbox/app.py").read_text()
    tree = ast.parse(source)
    canvas = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Canvas")
    main_window = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    canvas_methods = {node.name: node for node in canvas.body if isinstance(node, ast.FunctionDef)}
    tool_value_changed = next(node for node in main_window.body if isinstance(node, ast.FunctionDef) and node.name == "tool_value_changed")

    assert {"set_brush_radius", "_apply_tool_cursor"} <= canvas_methods.keys()
    assert "self.tool_mode in ('brush', 'pen')" in ast.unparse(canvas_methods["_apply_tool_cursor"])
    assert "self.tool_box.currentText() in ('Brush', 'Pen')" in ast.unparse(tool_value_changed)
    assert "self.canvas.set_brush_radius(value)" in ast.unparse(tool_value_changed)


def test_brush_defers_layer_previews_until_the_stroke_finishes():
    source = (Path(__file__).parents[1] / "src/lightbox/app.py").read_text()
    tree = ast.parse(source)
    main_window = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    methods = {node.name: ast.unparse(node) for node in main_window.body if isinstance(node, ast.FunctionDef)}
    assert "_update_layer_previews" not in methods["paint_mask"]
    assert "self._update_layer_previews()" in methods["finish_brush_edit"]
    assert "self.canvas.edit_finished.connect(self.finish_brush_edit)" in source


def test_add_layer_action_allows_choosing_any_other_layer():
    source = (Path(__file__).parents[1] / "src/lightbox/app.py").read_text()
    tree = ast.parse(source)
    main_window = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    method = next(node for node in main_window.body if isinstance(node, ast.FunctionDef) and node.name == "add_selected_layer")
    implementation = ast.unparse(method)

    assert 'QPushButton("Add layer…")' in source
    assert "if i != target" in implementation
    assert "QInputDialog.getItem" in implementation
    assert "self.project.add_layer(target, source)" in implementation
    assert "add_previous_layer" not in source


def test_full_mask_action_selects_the_entire_current_layer():
    source = (Path(__file__).parents[1] / "src/lightbox/app.py").read_text()
    tree = ast.parse(source)
    main_window = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    method = next(node for node in main_window.body if isinstance(node, ast.FunctionDef) and node.name == "full_mask")
    implementation = ast.unparse(method)

    assert 'QPushButton("Full mask"' in source
    assert "self.full_mask_button.clicked.connect(self.full_mask)" in source
    assert "self.record_history()" in implementation
    assert "self.project.fill_layer_mask(li)" in implementation
    assert "self.view_box.setCurrentText" in implementation
    assert "Selected mask" in implementation


def test_floating_parts_button_opens_diagnostic_layer_view():
    source=(Path(__file__).parents[1]/"src/lightbox/app.py").read_text()
    tree=ast.parse(source)
    main_window=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=="MainWindow")
    method=next(node for node in main_window.body if isinstance(node,ast.FunctionDef) and node.name=="highlight_floating_parts")
    implementation=ast.get_source_segment(source,method)
    assert 'QPushButton("Highlight floating parts"' in source
    assert "self.floating_parts_button.clicked.connect(self.highlight_floating_parts)" in source
    assert 'self.view_box.setCurrentText("Floating parts")' in implementation
    assert 'elif self.view=="Floating parts"' in source
    assert "floating_parts_preview(self.project.output_mask(layer_index))" in source


def test_delete_floating_parts_button_removes_only_detached_output_and_is_undoable():
    pytest.importorskip("PySide6")
    script = textwrap.dedent("""
        import os
        import numpy as np
        from PySide6.QtWidgets import QApplication
        from lightbox.app import MainWindow
        from lightbox.model import Project, Layer

        app=QApplication([])
        MainWindow._restore_session=lambda self:None
        window=MainWindow()
        window.show()
        mask=np.zeros((12,12),bool)
        mask[2:6,2:6]=True
        mask[9,9]=True
        window.set_project(Project(np.zeros((12,12,3),np.uint8),[Layer("Test",mask)]))
        app.processEvents()
        assert not window.delete_floating_parts_button.isVisible()
        window.view_box.setCurrentText("Floating parts")
        app.processEvents()
        assert window.delete_floating_parts_button.isVisible()
        window.delete_floating_parts_button.click()
        assert window.project.output_mask(0).sum()==16
        assert window.project.output_mask(0)[2:6,2:6].all()
        assert not window.project.output_mask(0)[9,9]
        assert len(window.undo_stack)==1
        window.view_box.setCurrentText("Image")
        app.processEvents()
        assert not window.delete_floating_parts_button.isVisible()
        os._exit(0)
    """)
    result=subprocess.run([sys.executable,"-c",script],env={**os.environ,"QT_QPA_PLATFORM":"offscreen"})
    assert result.returncode==0


def test_delete_floating_parts_control_is_wired_to_the_floating_view():
    source=(Path(__file__).parents[1]/"src/lightbox/app.py").read_text()
    tree=ast.parse(source)
    main_window=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=="MainWindow")
    methods={node.name:ast.unparse(node) for node in main_window.body if isinstance(node,ast.FunctionDef)}
    assert 'QPushButton("Delete floating parts")' in source
    assert "self.delete_floating_parts_button.clicked.connect(self.delete_floating_parts)" in source
    assert "layer_browser_layout.addWidget(self.delete_floating_parts_button)" in source
    assert "tr.addWidget(self.delete_floating_parts_button)" not in source
    assert "self.floating_parts_button.setVisible(view != 'Floating parts')" in methods["set_view"]
    assert "self.delete_floating_parts_button.setVisible(view == 'Floating parts')" in methods["set_view"]
    assert "self.record_history()" in methods["delete_floating_parts"]
    assert "remove_floating_parts(self.project, layer_index)" in methods["delete_floating_parts"]


def test_backlit_preview_excludes_the_current_segment_highlight():
    source=(Path(__file__).parents[1]/"src/lightbox/app.py").read_text()
    tree=ast.parse(source)
    main_window=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=="MainWindow")
    refresh=next(node for node in main_window.body if isinstance(node,ast.FunctionDef) and node.name=="refresh")
    conditions=[ast.unparse(node.test) for node in ast.walk(refresh) if isinstance(node,ast.If)]

    assert any(
        "self.view != 'Backlit preview'" in condition
        and "self.hovered_segment" in condition
        for condition in conditions
    )


def test_workspace_layout_preview_switching_and_zoom():
    pytest.importorskip("PySide6")
    script = textwrap.dedent(
        """
        import os
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
        from lightbox.app import MainWindow

        app = QApplication([])
        MainWindow._restore_session = lambda self: None
        window = MainWindow()
        window.show()
        app.processEvents()
        splitter = window.preview_splitter
        assert splitter.orientation() == Qt.Horizontal
        assert splitter.count() == 2
        assert splitter.widget(0).isAncestorOf(window.stage_title)
        assert splitter.widget(0).isAncestorOf(window.canvas_stack)
        assert splitter.widget(1).isAncestorOf(window.illustration)
        assert not splitter.childrenCollapsible()
        assert not window.illustration.isVisible()
        import numpy as np
        from lightbox.model import Project, Layer
        mask = np.ones((20, 30), bool)
        window.set_project(Project(np.zeros((20, 30, 3), np.uint8),
                                   [Layer("Front", mask), Layer("Rear", mask.copy())]))
        window.compare_button.click()
        app.processEvents()
        assert window.illustration.isVisible()
        before = splitter.sizes()
        splitter.setSizes([before[0] // 2, before[1] + before[0] // 2])
        app.processEvents()
        after = splitter.sizes()
        assert after[0] < before[0]
        assert after[1] > before[1]
        window.compare_button.click()
        app.processEvents()
        assert not window.illustration.isVisible()
        assert window.layer_settings_content.isVisible()
        assert not window.source_images.item(0).icon().isNull()
        layers = window.layers
        first, second = [layers.visualItemRect(layers.item(i)) for i in range(2)]
        assert first.bottom() < second.top()
        assert layers._insertion_at(second.topLeft()) == 1
        assert layers._insertion_at(second.bottomLeft()) == 2
        assert window.source_images.mapToGlobal(window.source_images.rect().center()).x() < window.canvas.mapToGlobal(window.canvas.rect().center()).x() < layers.mapToGlobal(layers.rect().center()).x()
        for name, button in window.view_buttons.items():
            button.click()
            assert window.view == name and button.isChecked()
        window.view_box.setCurrentText("Print detail")
        assert not any(button.isChecked() for button in window.view_buttons.values())
        from PySide6.QtWidgets import QPushButton
        controls = {b.accessibleName(): b for b in window.zoom_tools.findChildren(QPushButton)}
        controls["Zoom in"].click()
        assert window.canvas.zoom_target == 1.25
        controls["Zoom out"].click()
        assert window.canvas.zoom_target == 1
        controls["Zoom in"].click()
        window.zoom_reset.click()
        assert window.canvas.zoom_target == 1
        os._exit(0)
        """
    )
    environment = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    result = subprocess.run([sys.executable, "-c", script], env=environment)
    assert result.returncode == 0


def test_canvas_ratio_and_image_scale_controls_work_offscreen():
    script = textwrap.dedent('''
        import os
        import numpy as np
        from PySide6.QtWidgets import QApplication, QMessageBox, QInputDialog
        from lightbox.app import MainWindow
        from lightbox.model import Project, Layer
        app=QApplication([])
        MainWindow._restore_session=lambda self:None
        window=MainWindow()
        image=np.zeros((6,8,3),dtype=np.uint8)
        image[2:4,3:5]=255
        window.set_project(Project(image,[Layer("Test",np.ones((6,8),bool))]))
        QMessageBox.question=lambda *args,**kwargs:QMessageBox.Yes
        window.aspect_box.setCurrentIndex(1)
        assert window.project.image.shape==(8,8,3)
        QInputDialog.getDouble=lambda *args,**kwargs:(50,True)
        window.scale_image_button.click()
        assert window.project.image.shape==(8,8,3)
        assert window.project.layers[0].mask.sum()<64
        assert window.fit_image_button.isEnabled()
        os._exit(0)
    ''')
    result=subprocess.run([sys.executable,'-c',script],env={**os.environ,'QT_QPA_PLATFORM':'offscreen'})
    assert result.returncode==0
