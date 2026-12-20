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
    assert "floating_parts_preview(output)" in source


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
    assert "remove_floating_parts(self.project, layer_index, selection=(detached, hidden))" in methods["delete_floating_parts"]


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
        app.processEvents()
        assert window.compare_button.isChecked()
        assert window.illustration.isVisible()
        assert window.stage_title.isVisible()
        window.view_buttons["Selected mask"].click()
        window.project.segment_masks = [mask.copy()]
        window.layers.setCurrentRow(1)
        assert window.view == "Selected mask"
        assert window.stage_title.text() == "Rear  /  Layer 2"
        window.layers.setCurrentRow(0)
        def center_color():
            return window.illustration.source_pixmap.toImage().pixelColor(15, 10).name()
        from lightbox.app import LAYER_PREVIEW_COLORS
        assert center_color() == LAYER_PREVIEW_COLORS[0]
        window.paint_mask(5000, 5000, True)
        window.autosave_timer.stop()
        window.finish_brush_edit()
        assert center_color() == LAYER_PREVIEW_COLORS[1]
        window.project.segment_masks = []
        before = splitter.sizes()
        splitter.setSizes([before[0] // 2, before[1] + before[0] // 2])
        app.processEvents()
        after = splitter.sizes()
        assert after[0] < before[0]
        assert after[1] > before[1]
        assert window.stage_title.geometry().bottom() < window.compare_button.geometry().top()
        window.compare_button.click()
        app.processEvents()
        assert not window.illustration.isVisible()
        assert window.layer_settings_content.isVisible()
        assert not window.ai_quality.isVisible()
        window.segments_toggle.click()
        app.processEvents()
        assert window.ai_quality.isVisible()
        assert window.segments_content.layout().itemAt(0).widget() is window.ai_quality
        window.segments_toggle.click()
        assert not window.ai_quality.isVisible()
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


def test_brush_patches_match_full_render_without_rebuilding_canvas():
    pytest.importorskip("PySide6")
    script = textwrap.dedent("""
        import os
        import numpy as np
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication
        from lightbox.app import MainWindow
        from lightbox.model import Project, Layer

        app = QApplication([])
        MainWindow._restore_session = lambda self: None
        window = MainWindow()
        window._schedule_session_save = lambda: None
        rng = np.random.default_rng(43)
        image = rng.integers(0, 256, (64, 75, 3), dtype=np.uint8)
        layer = Layer("Test", rng.random(image.shape[:2]) > .5)
        layer.output_additions = rng.random(layer.mask.shape) > .9
        layer.output_subtractions = rng.random(layer.mask.shape) > .9
        window.set_project(Project(image, [layer]))
        window.show()
        app.processEvents()
        for view in ("Image", "Selected mask"):
            window.view_box.setCurrentText(view)
            window.refresh()
            grid_key = window.canvas._grid.cacheKey()
            for x, y, erase in [(0, 0, True), (9999, 9999, False),
                                (5000, 5000, True), (5300, 4800, False)]:
                with patch.object(window, "refresh", side_effect=AssertionError("full refresh")):
                    window.paint_mask(x, y, erase)
                partial = window.canvas.source_pixmap.toImage()
                window.refresh()
                assert partial == window.canvas.source_pixmap.toImage()
                assert window.canvas._grid.cacheKey() == grid_key
        layer.output_additions.fill(False)
        layer.output_subtractions.fill(False)
        window.brush.setValue(2)
        for dx, dy, sx, sy, angle in [(17, -8, 1, 1, 0), (-8, 6, 2, .7, 0),
                                      (6, 4, .75, 1.5, 37), (0, 0, 1, 1, 90)]:
            layer.mask.fill(False)
            layer.offset_x, layer.offset_y = dx, dy
            layer.scale_x, layer.scale_y = sx, sy
            layer.rotation_degrees = angle
            window.refresh()
            for erase in (False, True):
                with patch.object(window, "refresh", side_effect=AssertionError("full refresh")):
                    window.paint_mask(6000, 5000, erase)
                output = window.project.output_mask(0)
                assert bool(output[32, 45]) == (not erase)
                if dx == 17:
                    assert bool(layer.mask[40, 28]) == (not erase)
                    assert not layer.mask[32, 45]
                partial = window.canvas.source_pixmap.toImage()
                window.refresh()
                assert partial == window.canvas.source_pixmap.toImage()
        window.tool_box.setCurrentText("Transform")
        window.tool_box.setCurrentText("Brush")
        assert window.view == "Selected mask"
        layer.offset_x = 30
        layer.rotation_degrees = 0
        window.refresh()
        window.paint_mask(100, 5000, False)
        assert not layer.mask.any()
        os._exit(0)
    """)
    subprocess.run([sys.executable, "-c", script], check=True,
                   env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})


def test_subtract_displays_cutout_with_mismatched_saved_masks():
    pytest.importorskip("PySide6")
    script = textwrap.dedent("""
        import os
        import numpy as np
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication, QInputDialog
        from lightbox.app import MainWindow
        from lightbox.model import Project, Layer

        app = QApplication([])
        MainWindow._restore_session = lambda self: None
        window = MainWindow()
        window._schedule_session_save = lambda: None
        image = np.zeros((864, 16, 3), np.uint8)
        old = np.ones((850, 16), bool)
        cut = np.zeros_like(old)
        cut[425:, 4:8] = True
        target = Layer("Base", old, output_additions=np.zeros_like(old),
                       output_subtractions=np.zeros_like(old))
        cutter = Layer("Cut", cut, offset_x=2, output_additions=np.zeros_like(old),
                       output_subtractions=np.zeros_like(old))
        project = Project(image, [target, cutter])
        window.set_project(project)
        with patch.object(QInputDialog, "getItem", return_value=("Cut", True)):
            window.subtract_layer()
        assert window.view == "Selected mask"
        expected = np.ones((864, 16), bool)
        expected[432:, 6:10] = False
        assert np.array_equal(project.output_mask(0), expected)
        assert window.canvas.source_pixmap.toImage().pixelColor(7, 600).name() == "#12151b"
        window.undo()
        assert window.project.output_mask(0).all()
        os._exit(0)
    """)
    subprocess.run([sys.executable, "-c", script], check=True,
                   env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})


def test_edit_after_adding_then_subtracting_layers():
    pytest.importorskip("PySide6")
    script = textwrap.dedent("""
        import os
        import numpy as np
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication, QInputDialog
        from lightbox.app import MainWindow
        from lightbox.model import Project, Layer

        app = QApplication([])
        MainWindow._restore_session = lambda self: None
        window = MainWindow()
        window._schedule_session_save = lambda: None
        for offset in (0, 6):
            blank = np.zeros((40, 40), bool)
            cut = blank.copy()
            cut[15:26, 15:26] = True
            project = Project(np.zeros((40, 40, 3), np.uint8), [
                Layer("Base", blank.copy(), offset_x=offset),
                Layer("Fill", ~blank), Layer("Cut", cut)])
            window.set_project(project)
            with patch.object(QInputDialog, "getItem", side_effect=[
                    ("Layer 2: Fill", True), ("Cut", True)]):
                window.add_selected_layer()
                window.subtract_layer()
            window.brush.setValue(2)
            assert not project.output_mask(0)[20, 20]
            window.begin_brush_history()
            window.paint_mask(5000, 5000, False)
            window.finish_brush_edit()
            result = project.output_mask(0)
            assert result[20, 20] and not result[20, 24]
            assert window.canvas.source_pixmap.toImage().pixelColor(20, 20).name() == "#8b6cff"
            window.undo()
            assert not window.project.output_mask(0)[20, 20]
            window.redo()
            assert window.project.output_mask(0)[20, 20]
            window.paint_mask(5000, 5000, True)
            assert not window.project.output_mask(0)[20, 20]
            assert window.project.layers[1].mask.all()
            assert np.array_equal(window.project.layers[2].mask, cut)
            layer = window.project.layers[0]
            layer.output_subtractions[:] = cut
            window.tool_box.setCurrentText("Pen")
            window.brush.setValue(1)
            window.paint_mask(5000, 5000, False)
            assert window.project.output_mask(0)[20, 20]
            window.tool_box.setCurrentText("Brush")
            window.view_box.setCurrentText("Selected mask")
            window.paint_mask(5000, 5000, True)
            assert not window.project.output_mask(0)[20, 20]
            dot = blank.copy()
            dot[20, 24-offset] = True
            window.project.segment_masks = [dot]
            window._populate_segments()
            window.apply_segment("add")
            assert window.project.output_mask(0)[20, 24]
            assert not window.project.output_mask(0)[16, 16]
            window.project.image[16, 16-offset] = 255
            window.apply_wand((16-offset)*250, 4000, False)
            assert window.project.output_mask(0)[16, 16]
            assert not window.project.output_mask(0)[16, 17]
        os._exit(0)
    """)
    subprocess.run([sys.executable, "-c", script], check=True,
                   env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})


def test_face_down_export_checkbox_is_opt_in():
    pytest.importorskip("PySide6")
    script = textwrap.dedent("""
        from unittest.mock import patch
        from lightbox import app
        qt = app.QApplication([])
        app.MainWindow._restore_session = lambda self: None
        window = app.MainWindow()
        window.project = object()
        def accept(dialog):
            assert not dialog.face_down.isChecked()
            dialog.face_down.click()
            return app.QDialog.Accepted
        with patch.object(app.ExportDimensionsDialog, "exec", accept), \\
             patch.object(app.QFileDialog, "getExistingDirectory", return_value="out"), \\
             patch.object(app.QMessageBox, "information"), patch.object(app, "export", return_value=[]) as export:
            window.export_stls()
            assert export.call_args.kwargs["face_down"] is True
    """)
    subprocess.run([sys.executable, "-c", script], check=True,
                   env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})


def test_transform_pointer_tracking_and_release():
    pytest.importorskip("PySide6")
    script = textwrap.dedent("""
        import os
        import numpy as np
        from unittest.mock import Mock
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import Qt, QPoint
        from PySide6.QtTest import QTest
        from lightbox.app import MainWindow
        from lightbox.model import Layer, Project

        app = QApplication([])
        MainWindow._restore_session = lambda self: None
        MainWindow._schedule_session_save = lambda self: None
        w = MainWindow()
        mask = np.zeros((400, 400), bool)
        mask[100:180, 60:190] = True
        layer = Layer("Off center", mask.copy())
        w.set_project(Project(np.zeros((400,400,3), np.uint8), [layer]))
        w.show()
        w.tool_box.setCurrentText("Transform")
        app.processEvents()
        canvas = w.canvas
        w._update_layer_previews = Mock()
        w._schedule_session_save = Mock()

        def drag(start, delta):
            w._update_layer_previews.reset_mock()
            w._schedule_session_save.reset_mock()
            QTest.mousePress(canvas, Qt.LeftButton, Qt.NoModifier, start)
            QTest.mouseMove(canvas, start + delta / 2)
            w._update_layer_previews.assert_not_called()
            w._schedule_session_save.assert_not_called()
            QTest.mouseRelease(canvas, Qt.LeftButton, Qt.NoModifier, start + delta)
            w._update_layer_previews.assert_called_once()
            w._schedule_session_save.assert_called_once()
            assert np.array_equal(mask, layer.mask)
            return canvas._transform_rect()

        rect = canvas._transform_rect()
        delta = QPoint(30, 20)
        moved = drag(rect.center(), delta)
        assert (moved.center() - rect.center() - delta).manhattanLength() <= 3
        resized = drag(moved.bottomRight(), delta)
        assert (resized.topLeft() - moved.topLeft()).manhattanLength() <= 4
        assert (resized.bottomRight() - moved.bottomRight() - delta).manhattanLength() <= 4
        handle = canvas._rotation_handle(resized).center()
        rotated = drag(handle, QPoint(20, 0))
        assert layer.rotation_degrees < 0
        assert (rotated.center() - resized.center()).manhattanLength() <= 5
        os._exit(0)
    """)
    subprocess.run([sys.executable, "-c", script], check=True,
                   env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
