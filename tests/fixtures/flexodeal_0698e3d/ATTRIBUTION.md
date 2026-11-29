# Flexodeal reference fixture attribution

The six upstream inputs and the accompanying [license](LICENSE) come from
[Javier Almonacid et al.'s Flexodeal repository at `0698e3d`](https://github.com/javieralmonacid/flexodeal/tree/0698e3d87d7261c81437d410dda161fe3b8efcbf).
The [upstream inventory](manifest.json) identifies the unmodified copies and
the exact GNU Lesser General Public License v2.1 text supplied by the project.
The [paper](https://doi.org/10.1137/22M1506985) and its [CC BY 4.0
preprint](https://arxiv.org/abs/2207.02421v1) are separate from those inputs.

The three continuum reference archives (`fixed-end-activation.tar.gz`,
`passive-cyclic.tar.gz`, and `repository-default-fields.tar.gz`) contain both
numerical simulation results and Flexodeal inputs. They retain the upstream
markers and enable two binary-output flags in the upstream `parameters.prm`.
Fixed-end activation changes the strain control file; passive cyclic changes
the activation control file. Both controls are unchanged in the default-fields
archive. The archive member timestamps record 5 September 2026 for those
inputs. The accompanying Flexodeal license applies to the upstream material
in those archives too; do not redistribute them without the license and this
notice. Review any applicable LGPL modification-notice requirements before
release of these frozen archives. The material-point archive already embeds
the upstream license as `source-LICENSE`, next to its caller and reference
inputs. No upstream simulator executable or C++ implementation is in these
archives.
