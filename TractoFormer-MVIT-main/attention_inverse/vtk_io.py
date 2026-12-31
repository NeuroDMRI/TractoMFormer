"""Write selected line geometry and provenance without modifying the source VTP."""
import numpy as np


def read_lines(subject):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    if not subject.vtp.is_file():
        raise FileNotFoundError(subject.vtp)
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(subject.vtp))
    reader.UpdateInformation()
    for i in range(reader.GetNumberOfPointArrays()):
        name = reader.GetPointArrayName(i)
        reader.SetPointArrayStatus(name, int(name == "cluster_idx"))
    reader.Update()
    mesh = reader.GetOutput()
    if mesh.GetNumberOfLines() != len(subject.xy) or mesh.GetNumberOfCells() != len(subject.xy):
        raise ValueError("Expected one VTP line per embedding row and no other cells")
    cluster = mesh.GetPointData().GetArray("cluster_idx")
    if cluster is None:
        raise ValueError("Missing cluster_idx. Use the matching tracts VTP from append_tracts.py")
    lines = mesh.GetLines()
    offsets = vtk_to_numpy(lines.GetOffsetsArray())
    conn = vtk_to_numpy(lines.GetConnectivityArray())
    labels = vtk_to_numpy(cluster).reshape(-1)
    if np.any(np.diff(offsets) < 2):
        raise ValueError("Invalid polyline")
    for start in range(0, len(subject.xy), 8192):
        stop = min(len(subject.xy), start + 8192)
        points = conn[offsets[start]:offsets[stop]]
        expected = np.repeat(subject.labels[start:stop], np.diff(offsets[start:stop+1]))
        if not np.array_equal(labels[points], expected):
            raise ValueError("VTP cluster_idx and H5 tract_list disagree")
    return mesh


def write_lines(path, mesh, subject, ids, pixels, z, *, field="AttentionZ"):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

    if path.exists():
        raise FileExistsError(path)
    if not len(ids):
        return
    lines = mesh.GetLines()
    old = vtk_to_numpy(lines.GetOffsetsArray())
    lengths = old[ids+1] - old[ids]
    offsets = np.r_[0, lengths.cumsum()].astype("i8")
    indices = np.repeat(old[ids] - offsets[:-1], lengths) + np.arange(offsets[-1])
    points = vtk_to_numpy(lines.GetConnectivityArray())[indices]
    xyz = vtk_to_numpy(mesh.GetPoints().GetData())[points]

    out = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(xyz, deep=True))
    out.SetPoints(pts)
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                  numpy_to_vtkIdTypeArray(np.arange(len(points), dtype="i8"), deep=True))
    out.SetLines(cells)
    for key, values in {"SourceCellId": ids.astype("i4"), "TractIndex": subject.labels[ids].astype("i4"),
                        "PixelLRC": pixels[ids].astype("i4"), field: z.ravel()[pixels[ids]]}.items():
        array = numpy_to_vtk(values, deep=True)
        array.SetName(key)
        out.GetCellData().AddArray(array)
    writer = vtk.vtkPolyDataWriter()
    writer.SetHeader("TractoMFormer | original VTP line IDs | SPACE=RAS")
    writer.SetFileTypeToBinary()
    writer.SetFileVersion(42)
    writer.SetFileName(str(path))
    writer.SetInputData(out)
    if writer.Write() != 1 or writer.GetErrorCode():
        raise OSError(path)
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    check = reader.GetOutput()
    if (not np.array_equal(vtk_to_numpy(check.GetCellData().GetArray("SourceCellId")), ids)
            or not np.array_equal(vtk_to_numpy(check.GetLines().GetOffsetsArray()), offsets)
            or not np.array_equal(vtk_to_numpy(check.GetPoints().GetData()), xyz)):
        raise OSError(f"VTK readback failed: {path}")
