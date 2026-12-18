# Input templates

[中文](README.zh.md)

The files here are the OpenMolcas input templates of the case and can be edited directly. `prepare` generates inputs from the selected templates and leaves the templates themselves untouched. Default templates are kept under `scripts/preparation/templates/` in the installation; this directory holds the editable copies of the standard example.

Templates are selected in the following order: first a path given explicitly as `templates.<role>` in the YAML file, then the file `templates/<backend>/<default file name>` under the stage-00 directory, and only then the default template of the same name in the installation. An explicitly given path has to exist; otherwise the preparation stops with an error instead of using a default. Relative paths are resolved from the stage-00 directory containing the YAML file.

```yaml
templates:
  cas: templates/openmolcas/cas.in
  caspt2: templates/openmolcas/caspt2.in
  fragment_reference: templates/openmolcas/fragment_reference.in
  aggregate_reference: templates/openmolcas/aggregate_reference.in
  integrals: templates/openmolcas/integrals_ricd.in
```

After the `templates` block has been removed, a file of the same name here is still used; the installed default is used only if the case lacks a corresponding file.

| Role | Stage | Use |
| --- | --- | --- |
| `cas` | 01 | Main input of the monomer CASSCF calculation, including the export of the wavefunction and the place where the CASPT2 input is inserted. |
| `caspt2` | 01 | Rendered and inserted into the main CASSCF input; omitted when `caspt2.enabled: false`. |
| `fragment_reference` | 02 | One-electron integral calculation in C1 at each fragment position (RunFile and OneInt). |
| `aggregate_reference` | 03 | One-electron integral calculation in C1 for the aggregate of the current `project`. |
| `integrals` | 04 | Integral input for the current backend and integral method (RICD or CD). |

Placeholders are written as `{{UPPER_CASE_KEY}}`. They are replaced as text only, without shell expansion or evaluation; OpenMolcas's `$Project` and `$CurrDir` are left for OpenMolcas to expand at run time. Native input lines supported by the backend can be added; keeping C1 symmetry, the necessary data exports and the data formats required by the later stages is your responsibility. The path, size, modification time and full text of the templates in use enter the comparison that decides whether two monomer calculations are the same, so a changed template makes an earlier calculation of the same name count as different. Results outside stage 01 belong to the `project` that produced them, and a `project` takes its templates from the case alone.

[openmolcas/](openmolcas/README.md) describes the templates.
