# Phase 2: Does the model need spiral arms to classify a galaxy as Spiral?

## Research question

**Does the AstroVision classifier need visible spiral arms to classify a
galaxy as Spiral?**

The experiments investigate which image regions contribute to the
model's Spiral prediction. They use Grad-CAM to examine where the
model's activations are concentrated and image-blurring experiments to
test how predictions change when selected regions are blurred.

## 1. Grad-CAM: Where does the model focus?

Grad-CAM heatmaps were generated for 10 randomly selected spiral
galaxies from Galaxy10_DECals. The model's Spiral confidence ranged from
59.89% to 99.97%; only one galaxy had a confidence below 90%.

The average heatmap for all 10 galaxies was compared with the average
heatmap for the nine galaxies with at least 90% Spiral confidence. The
two average heatmaps look very similar. In both, the strongest
activation is concentrated around the central part of the image, with
much weaker activation in the outer regions.

**Takeaway:** The average Grad-CAM maps suggest that the model's
strongest activations are concentrated near the centre rather than along
the outer parts of the galaxies. This does not, by itself, prove that
the model ignores spiral arms: Grad-CAM shows where features contribute
to the selected prediction, but it does not establish that a region is
necessary for the classification.

## 2. Blurring selected galaxy regions

The images were divided into regions:

1.  Central region
2.  Outer annulus (ring surrounding the central region)
3.  Central bar
4.  Bulge

Each region was blurred separately. The whole galaxy was also blurred as
a reference condition. The Spiral classification confidence was recorded
for each modified image.

Of the 10 spirals, 9 have more than 90% Spiral confidence in the
original image (galaxy 12471 has 60%). After blurring the outer annulus,
7 of 10 stay above 90% (10752, 8498 and 9249 drop below). After blurring
the whole galaxy, only 2 of 10 stay above 90% (8519 and 8552).

**Takeaway:** For the Galaxy10 examples, blurring the outer annulus
often had little effect on Spiral confidence, whereas blurring the
central region could have a larger effect. The effect varied between
galaxies. These results suggest that information in the central part of
the image can be important to the classifier, but they do not identify
which specific central feature is responsible.

## 3. Repeating the regional-blurring experiment on external images

The regional-blurring experiment was repeated on three galaxies from
outside Galaxy10_DECals:

-   `eso9845d.jpg`
-   `Hubble_NGC5643_potw2450a.jpg`
-   `potw2114a.jpg`

For all three images, the model retained a high Spiral probability after
the different regions were blurred.

  ----------------------------------------------------------------------------------
  Galaxy                                   Original Spiral Lowest Spiral probability
                                               probability   after regional blurring
  ------------------------------ ------------------------- -------------------------
  eso9845d.jpg                                     99.889%                   99.870%

  Hubble_NGC5643_potw2450a.jpg                     99.821%                   99.798%

  potw2114a.jpg                                    98.497%                   98.443%
  ----------------------------------------------------------------------------------

**Takeaway:** For these three external images, blurring the central
region, outer annulus, central bar, bulge, or whole image caused only
very small changes in Spiral confidence. The classifier remained highly
confident in all conditions. This is a small sample, so the result
should be treated as an observation about these images rather than a
general conclusion about external galaxies.

## 4. Blurring manually selected spiral-arm regions

To test the role of the arms more directly, polygons were drawn around
spiral-arm regions in one Galaxy10_DECals image and one external
high-resolution image. One arm was blurred first, followed by both arms.
The selected regions were then expanded to cover a larger area.

**Takeaway:**

-   For the external high-resolution image, blurring one or both
    selected arms had only a small effect on Spiral confidence.
-   For the Galaxy10_DECals image (galaxy 8045), blurring the original,
    relatively small polygons (1.2% of the image for one arm, 1.8% for
    both arms) did not lower the prediction. Spiral confidence stayed at
    99.9% (99.92% before, 99.94% after).
-   After expanding the selected regions (3.1% of the image for one arm,
    5.4% for both arms), Spiral confidence still stayed at 99.9%
    (99.94% after blurring).

In both images the blurred arms are still visible, and the model keeps
the answer Spiral with very high confidence. The expanded masks may also
cover inter-arm regions and other visual details, not just the spiral
arms themselves.

## 5. Overall conclusion

The experiments do not support a simple yes-or-no answer. **The
AstroVision classifier does not appear to rely exclusively on clearly
visible spiral arms to classify a galaxy as Spiral.** Several galaxies
retain very high Spiral confidence after the arms or other regions have
been blurred.

Blurring the arm regions, even the expanded ones, did not lower the
Spiral confidence in any of the tested images. Blurring softens the arms
but leaves them visible, so these tests cannot show whether the model
would still say Spiral if the arms were fully gone.
Regional-blurring experiments further suggest that the central part of
the image can influence the prediction more strongly than the outer
annulus in some cases.

Overall, the importance of spiral-arm information appears to vary
between galaxies. The model may use a combination of central features,
large-scale morphology, texture, and other visual cues. The current
experiments cannot isolate the contribution of spiral-arm morphology
alone.

## 6. Limitations and next steps

The findings are preliminary and have several limitations:

-   **Small sample size:** The Grad-CAM average uses 10 randomly
    selected Galaxy10_DECals galaxies, while the external-image
    regional-blurring experiment uses only three galaxies.
-   **Blurring is not selective removal:** Gaussian blurring removes
    fine detail and texture as well as making structures less distinct.
    A change in confidence cannot therefore be attributed exclusively to
    the loss of spiral-arm morphology.
-   **Approximate masks:** The arm polygons are manually drawn. Expanded
    masks may include inter-arm areas or other galaxy structures.
-   **Image differences:** The Galaxy10_DECals and external images may
    differ in resolution, processing, framing, and appearance. Their
    responses should not be compared as if only the dataset source had
    changed.
-   **Grad-CAM interpretation:** A bright Grad-CAM region indicates a
    region associated with the model's prediction; it does not prove
    that the region is necessary or sufficient for that prediction.

**Next steps:** Repeat the arm-blurring experiment on a larger, varied
sample of spiral galaxies. Use masks with comparable coverage, include
control masks of similar size in non-arm regions, and report the change
in Spiral probability for each galaxy. This would help distinguish the
effect of arm morphology from the general effect of blurring image
information.
