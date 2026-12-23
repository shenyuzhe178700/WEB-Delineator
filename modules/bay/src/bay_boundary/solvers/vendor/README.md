# Bay solvers

The adapters load these implementations separately. The public copy uses relative fallback paths for standalone runs.

| File | Original SHA-256 | Packaged SHA-256 |
| --- | --- | --- |
| headland_channel_v19.py | 462322B8C1E97C19F08BB5F05812CBD6A22F194A39C8CC1377DE9258492F1DF1 | 462322b8c1e97c19f08bb5f05812cbd6a22f194a39c8cc1377de9258492f1df1 |
| headland_base.py | 359CC0887E88C210D700F7DFC35687BA9A1AF7C081061246FA200A921B52A192 | fc36cbb9c05742eca114361c70eb1b22789950a6d6c8d75c7e15103560bffd4d |
| island_chain_pipeline.py | 429D7F1D5EC8EFCB3D0D66A8B48ED987D4036B47962F3C91BD59C9E8C34C65C1 | 4da1f4f64be25f56f7d7568a4b543449ba944f456e090daeca661892d7bcf19a |

The island-chain solver derives from the August 8 implementation (SHA-256 0F5A5DFEA10CB97D4AABB217BA6B7F6FADA24292FA76AE4305166C1A019CED88). It adds decision logging and an optional outer-boundary control before the second stage. The special headland adapter isolates the v19 multichannel solver from the ordinary single-headland route.
