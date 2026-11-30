# Model recipes

Production-ready deployment recipes for supported diffusion models on AWS Trainium.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} WAN 2.2 T2V
:link: wan22-t2v-14b
:link-type: doc

Text-to-video recipe for WAN 2.2 A14B on Trainium.
:::

:::{grid-item-card} WAN 2.2 I2V
:link: wan22-i2v-14b
:link-type: doc

Image-to-video recipe for WAN 2.2 A14B on Trainium.
:::

:::{grid-item-card} HunyuanVideo-1.5 T2V
:link: hunyuanvideo-1-5
:link-type: doc

Text-to-video recipe for HunyuanVideo-1.5 (480p and 720p) on Trainium.
:::

:::{grid-item-card} LTX-2.3
:link: ltx2-22b
:link-type: doc

Text-to-video and image-to-video recipe, with a synchronized audio track, for LTX-2.3 22B
on Trainium.
:::

:::{grid-item-card} MiniMax-H3
:link: minimax-h3
:link-type: doc

Text-to-audio-video and first/last-keyframe-to-audio-video recipe, with a soundtrack, for MiniMax-H3 on Trainium.
:::

:::{grid-item-card} FLUX.3 Action
:link: flux3-action
:link-type: doc

DROID robot policy served over the OpenPI WebSocket on Trainium.
:::

:::{grid-item-card} LingBot-World-V2
:link: lingbot-world-v2
:link-type: doc

Real-time camera-controlled image-to-video world model, streamed over the realtime video WebSocket on Trainium.
:::

::::

:::{toctree}
:maxdepth: 1
:hidden:

WAN 2.2 T2V <wan22-t2v-14b>
WAN 2.2 I2V <wan22-i2v-14b>
HunyuanVideo-1.5 T2V <hunyuanvideo-1-5>
LTX-2.3 <ltx2-22b>
MiniMax-H3 <minimax-h3>
FLUX.3 Action <flux3-action>
LingBot-World-V2 <lingbot-world-v2>
:::
