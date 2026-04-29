# SeamFuse: Seam-Aware Tiled Diffusion — Presentation Script

## P1 — Title

Hi everyone. Kim and I are going to walk you through our work, **SeamFuse: Seam-Aware Tiled Diffusion**, which builds on top of the Tiled Diffusion paper.

## P2 — Background: Tiled Diffusion problem setup

Let's start with a quick recap of Tiled Diffusion. The problem setup is: we have several input images, we tell the diffusion model how they're supposed to be stitched together — basically the tiling topology — and the model outputs a single seamlessly tiled image. One thing worth pointing out though: Tiled Diffusion only handles vertical or horizontal stitching. It doesn't deal with rotated stitching.

## P3 — Background: Tiling Constraint & Similarity Constraint

This slide shows the two main contributions of the original Tiled Diffusion paper — the **Tiling Constraint** and the **Similarity Constraint**.

The Tiling Constraint is applied to the latent *before* it goes into the UNet. The idea is pretty simple: we pad the edge strip of image 2 onto the edge of image 1, so that when the UNet processes image 1's latent, it can already see image 2's edge content — and vice versa.

The Similarity Constraint is applied to the noise *after* the UNet, and it's a bit more brute-force: we directly force the edge regions of the two images to share the same noise. This pushes them toward a seamless stitch.

## P4 — Limitation: orientation inconsistency

That's the original Tiled Diffusion. But the method has a clear limitation: it doesn't handle the case where image 2 is rotated 90 degrees before being stitched with image 1 — what we call **orientation inconsistency**. I think there are two reasons why it breaks down:

- **First**, the low-level convolution kernels in the UNet are trained to recognize specific patterns — vertical trees, horizontal clouds, things like that. Once those patterns get rotated, the kernels can't recognize them anymore, and you end up with semantic confusion.
- **Second**, the higher-level priors in the UNet are entangled with positional information. During training, the model implicitly learns that certain objects belong in certain positions, and that prior is baked into the attention parameters. Once you rotate the input, that assumption is broken, so the denoising result gets noticeably worse.

## P5 — Method overview

This figure gives an overview of our method. Roughly the pipeline goes like this:

We take two input images of size 28×28 — to be honest, this is a slight simplification, because the image size and the latent size aren't necessarily the same, but for this slide let's just assume the latent is also 28×28. We pass them through a Tiled Diffusion that we've improved with a **Change Map**, which gives us a *guide latent*. Then we apply **SDEdit** as a post-processing step, which gives us the final refined output.

So there are two key components here — the Change Map and SDEdit — and I'll walk through each of them in detail.

## P6 — Component 1: Diffusion with Change Map

The first piece is **diffusion with a change map**. The change map is a per-pixel mask, where every pixel has a continuous value between 0 and 1.

- A value of 0 means the pixel is unlocked from the very beginning and goes through the full denoising process.
- A value of 1 means the pixel stays locked the whole time and is never denoised.

We use a threshold $t/T$ that grows over time. Whenever a pixel's value drops below the current threshold, that pixel gets unlocked and starts denoising. You can see clearly from the figure on top that as time progresses, more and more pixels become unlocked.

The key idea here is that the *critical* parts of the image get unlocked early and denoised thoroughly, while the *peripheral* parts go through far fewer denoising steps — so they don't get over-denoised into something distorted.

## P7 — Component 2: Seam Refinement via SDEdit

The second piece is **seam refinement via SDEdit**. This module takes the output latent from Tiled Diffusion, and crops out the middle 28×28 region — which contains half of the left latent and half of the right latent. We then add noise to this seam region and denoise it back, essentially running it through a vanilla diffusion pass, to get the refined result $I_4$. Finally we concatenate $I_4$ with the two side strips that were cropped off earlier, producing the final output.

What I think is nice about this compared to the original Tiled Diffusion: SDEdit gets to see a fairly complete view of both latents at once, and can make adjustments based on the global information from both images. The original Tiled Diffusion does reference the other image at the edges, but at the end of the day it still processes the two images *separately*. Once you stitch them, there's no real way to tell whether the global composite actually makes sense.

## P8 — Experiments

Now for the experiments. I'm showing two example pairs here. The top row is the input — the left image stays as-is, and the right image is rotated 90 degrees and then naively concatenated, without any processing. The middle row is the output from the original Tiled Diffusion, and the bottom row is the output from our method.

If you compare the seams in rows 2 and 3, you can faintly see that row 2 still has a vertical seam running down the middle of the composite, while row 3 looks much more natural. Let's zoom in to take a closer look on the next slide.

## P9 — Zoom-in comparison

In the first column, the area circled in red — hopefully you can faintly see a vertical dividing line in the top image, while the bottom image doesn't have that line.

In the second column, the area circled in red is visibly distorted, and the pebbles in that region don't look very plausible. Our result on the bottom, by contrast, looks much more coherent.

I think these results give a pretty clear demonstration of how well our method works.

## P10 — Handoff

Thank you, everyone. I'll now hand it over to Kim for his part.
