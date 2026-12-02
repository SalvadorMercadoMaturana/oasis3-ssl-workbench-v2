# Informe del código: arquitectura y pesos

Estado al 2026-11-25. **La idea en una línea:** un encoder 3D aprende **sin etiquetas** (SSL)
mirando dos cubos de hipocampo. Después se congela, y una regresión logística (la *sonda*) mide
cuánto AD/HC quedó en sus vectores. Los resultados están en los anexos.

```text
MRI T1 (MNI, 2 mm) → 2 cubos de hipocampo 2×32³ → ConvNeXt-T 3D → vector de 768 → sonda AD/HC
                                                     ↑ pesos: ImageNet inflado a 3D, luego SSL
```

## 1. Lo que entra: el cubo

![cubo, inflado y red](figures_guia/cubo_e_inflado.png)

- **Imagen:** T1 registrada a MNI, 2 mm por vóxel (97×115×97). Intensidad llevada a [0, 1] con los percentiles 1–99 del tejido.
- **Cubos:** uno por hipocampo, de 32³ vóxeles (64 mm), centrados en la posición media del hipocampo en la población. Se cortan una sola vez y se guardan en `data/roi3d/hippo_s32.npy`, con margen hasta 38³ para poder recortar y girar.
- **Entrada de la red:** 2 canales = [hipocampo izquierdo, hipocampo derecho espejado]. Con el espejo, ambos quedan con la misma orientación.
- **La sonda** ve el cubo central limpio. **El SSL** ve dos versiones aumentadas del mismo cubo (las "vistas").

## 2. El split

![split externo de 5 pliegues](figures_final/split.png)

- Los 880 sujetos AD/HC se reparten en **5 pliegues** con el mismo 23 % de AD y la misma mezcla de edades. Cada pliegue es el test una vez. El pliegue 0 es `split_deploy`.
- En cada vuelta, **el SSL** entrena con ~743 sujetos **sin etiquetas**. **La sonda** se entrena sólo con AD y HC **emparejados por edad** (~147 + 147), para que no aprenda "edad". **El test** conserva la prevalencia y las edades reales, y no lo ven ni el SSL ni la sonda.
- Siempre por sujeto: un sujeto nunca queda en dos grupos.

## 3. La arquitectura

**El backbone (el mismo para los 4 métodos): ConvNeXt-Tiny 3D, 31,3 M parámetros.**

```text
entrada 2×32³
  stem 4³, paso 4      →  96 × 8³   + 3 bloques
  reducción 2³         → 192 × 4³   + 3 bloques
  reducción 2³         → 384 × 2³   + 9 bloques
  reducción 2³         → 768 × 1³   + 3 bloques
  promedio global      → h = vector de 768      ← esto es lo que usa la sonda

bloque: conv profunda 7×7×7 → LayerNorm → lineal C→4C → GELU → lineal 4C→C → ×γ → + atajo
```

**Encima del backbone, cada método pone una cabeza que sólo sirve para entrenar:**

| Método | Cabeza | Qué aprende | Vistas |
|---|---|---|---|
| VICReg | proyector 768→2048→2048→2048 | que las dos vistas den el mismo vector, sin que los vectores colapsen (invarianza + varianza + covarianza) | `geo`: recorte suave y giro ±5° |
| BYOL | proyector 768→4096→256 + predictor 256→4096→256 | predecir el vector que da una **copia lenta** de la red para la otra vista | `noise`: ruido gaussiano |
| DINOv2 | cabeza DINO 768→2048→2048→256 → 256 prototipos | imitar la distribución sobre prototipos de un **profesor** (copia lenta) | `elastic`: deformación elástica |
| Rotación | 768→2048→24 | adivinar cuál de las 24 rotaciones de 90° se le aplicó al cubo | `geo` |

![arquitecturas de los 4 métodos](figures_final/arquitecturas.png)

## 4. Los pesos: de dónde salen, qué se entrena y qué se guarda

1. **Punto de partida:** el ConvNeXt-Tiny de torchvision entrenado en **ImageNet-1k** (fotos 2D, 27,8 M parámetros).
2. **Inflado a 3D (I3D):** cada filtro 2D de k×k se copia k veces en profundidad y se divide por k, así que pasa a k×k×k. Un volumen que no cambia en profundidad da exactamente la misma respuesta que la imagen 2D (diferencia máxima 3·10⁻⁶): la red 3D arranca sabiendo lo que aprendió en ImageNet. En la primera capa, los filtros de los 3 colores se suman (escala de grises) y se reparten entre los 2 canales. LayerNorm, capas lineales y γ se copian tal cual. Ahora son 31,3 M parámetros. **Este encoder, sin más entrenamiento, es la referencia "sin SSL".**
3. **Entrenamiento SSL:** se entrenan **todos** los pesos del backbone (ninguna capa congelada) más la cabeza. Las etiquetas no se usan nunca.
   - **BYOL y DINOv2** tienen además una **copia** del backbone y de la cabeza que no recibe gradiente. Esa copia se actualiza como media móvil: copia = τ·copia + (1 − τ)·red, con τ de 0,996 a 1 en BYOL y de 0,99 a 1 en DINOv2.
   - **VICReg y rotación** tienen una sola red.
4. **Qué se evalúa:** el backbone. En DINOv2 se evalúa la copia (el profesor). Las cabezas se descartan.
5. **Sonda:** el backbone queda **congelado**. Los únicos pesos que ven etiquetas son los de la regresión logística (768 + 1) y su estandarización, ajustados con los ~294 sujetos emparejados.
6. **Supervisado (referencia):** el mismo backbone inflado más una capa lineal, entrenados enteros **con** etiquetas.

| Pesos | Salen de | ¿Se entrenan? | ¿Ven etiquetas? |
|---|---|---|---|
| Backbone | ImageNet-1k inflado a 3D | sí, con SSL | no |
| Cabeza SSL | al azar | sí, con SSL; después se descarta | no |
| Copia lenta (BYOL, DINOv2) | copia del backbone | por media móvil, sin gradiente | no |
| Sonda (regresión logística) | — | sí, con el backbone congelado | **sí** |
| Supervisado | ImageNet-1k inflado | todo, de punta a punta | **sí** |

**Dónde quedan los pesos:**
- `encoder.pt`: el encoder evaluado, en fp16 (`--export-encoder`).
- `encoders.pt`: el backbone y su copia, en fp32 (`--export-encoders`).

Están en `campaign_ssl3d_runpod/epochs200/runs/<tag>/<corrida>/`. El modelo desplegable está en
`deploy/ad_mri_v2/` (3 encoders BYOL + sonda; ver `MODEL_CARD.md`).

## 5. Dónde está cada cosa en el código

**Datos**
- El normalizador de intensidad: [`normalize_volume`](../src/t5_ssl/data/normalization.py#L28)
- El generador del cubo: [`build_cache`](../src/t5_ssl/data/cubes.py#L79); se lanza con [`build_roi_caches.py`](../scripts/1_data/build_roi_caches.py)
- El recorte de los dos cubos: [`crop_cubes`](../src/t5_ssl/data/cubes.py#L252); el espejo izq./der.: [`swap_hemispheres`](../src/t5_ssl/data/views3d.py#L39)
- El cargador (una sesión al azar por sujeto en cada época): [`ROI3DDataModule`](../src/t5_ssl/data/roi3d.py#L228)
- Las augmentations (vistas): [`ROIView3DTransform`](../src/t5_ssl/data/views3d.py#L87); las recetas `geo`, `noise` y `elastic`: [`AUG_RECIPES`](../src/t5_ssl/recipes.py#L419)
- El split: [`make_split_deploy.py`](../scripts/2_splits/make_split_deploy.py) y [`make_split_outer.py`](../scripts/2_splits/make_split_outer.py)

**Modelo y pesos**
- El backbone: [`ConvNeXt3DBackbone`](../src/t5_ssl/models/backbones/convnext3d.py#L25)
- El inflado de pesos 2D → 3D: [`inflate_conv`](../src/t5_ssl/models/backbones/inflate3d.py#L29)
- Cómo se elige el backbone por nombre: [`build_encoder`](../src/t5_ssl/models/backbones/factory.py#L202) y [`BACKBONES`](../src/t5_ssl/recipes.py#L167)
- Las cabezas: [`MLPProjector`](../src/t5_ssl/models/heads/projector.py#L9) y [`DINOHead`](../src/t5_ssl/models/heads/dino_head.py#L10)
- Las pérdidas: [VICReg](../src/t5_ssl/losses/vicreg.py#L17), [BYOL](../src/t5_ssl/losses/byol.py#L10), [DINOv2](../src/t5_ssl/losses/dinov2.py#L65), [rotación](../src/t5_ssl/models/pretext_module.py#L270)
- Cada método: la [base común](../src/t5_ssl/models/ssl_module.py#L36), [VICReg](../src/t5_ssl/models/vicreg_module.py#L14), [BYOL](../src/t5_ssl/models/byol_module.py#L16), [DINOv2](../src/t5_ssl/models/dinov2_module.py#L18), [rotación](../src/t5_ssl/models/pretext_module.py#L163)
- La copia lenta (media móvil): [`_ema_update`](../src/t5_ssl/models/ssl_module.py#L400)
- Qué encoder se evalúa y qué se guarda: [`evaluated_encoder`](../train.py#L415) y [`save_artifacts`](../train.py#L480)
- Los tamaños de cabezas y pérdidas: [`configs/model/`](../configs/model) y [`configs/loss/`](../configs/loss); el optimizador: [`configs/optimizer/`](../configs/optimizer)

**Entrenar y evaluar**
- El punto de entrada: [`train.py`](../train.py#L62); los nombres de receta → configuración: [`recipes.overrides`](../src/t5_ssl/recipes.py#L533); las 4 recetas finales: [`jobs_ingest.METHODS`](../scripts/3_train/jobs_ingest.py#L36)
- La sonda: [`make_probe`](../src/t5_ssl/evaluation/protocol_v2.py#L277) y [`evaluate`](../src/t5_ssl/evaluation/protocol_v2.py#L342)
- El supervisado: [`train_supervised.py`](../scripts/3_train/train_supervised.py)

```bash
python train.py --model byol --variant wide_dproj0.1 --aug-recipe noise --backbone convnext_tiny \
  --epochs 50 --seed 1 --set data.manifest_path=campaign_ssl3d_runpod/split_deploy/manifest.csv
```

> **Ojo:** pasa siempre `--backbone convnext_tiny`. Sin ese flag, BYOL usa ResNet-18 y DINOv2 usa ViT-S
> (los defaults viejos de [`DEFAULT_BACKBONE`](../src/t5_ssl/recipes.py#L196)).

## 6. El código principal de cada cosa

Fragmentos copiados del repo; `# ...` marca lo que se recortó. Los comentarios después de `#  ←`
son míos. Los tamaños (anchos de las cabezas, pesos de las pérdidas, lr) no están acá: vienen
de Hydra ([`configs/`](../configs) y [`VARIANTS`](../src/t5_ssl/recipes.py#L64)).

### 6.1 El split: [`make_split_deploy.py`](../scripts/2_splits/make_split_deploy.py#L114)

El test tiene la prevalencia real y se reparte por tercios de edad. Los etiquetados se parean
1 AD : 1 HC en bins de 2,5 años. El resto de los sujetos queda solo para el SSL.

```python
test_n = {"AD": args.test_ad, "HC": round(args.test_ad * len(pool["HC"]) / len(pool["AD"]))}
for diagnosis, members in pool.items():
    cuts = np.quantile([age(s) for s in members], [1 / 3, 2 / 3])
    # ...
    for key, n in allocate(test_n[diagnosis], strata).items():
        test.update(rng.sample(sorted(strata[key]), n))
# ---- labeled train/val: 1:1 age matching inside 2.5-year bins
for b in sorted(set(bins["AD"]) | set(bins["HC"])):
    n = min(len(bins["AD"][b]), len(bins["HC"][b]))
    for diagnosis in ("AD", "HC"):
        labeled[diagnosis] += rng.sample(sorted(bins[diagnosis][b]), n)
# ...
    else:  # SSL-only: every session
        out_rows += [row_of("train", r, "1" if r["idx"] == first["idx"] else "0", "0")
```

### 6.2 El normalizador: [`normalize_volume`](../src/t5_ssl/data/normalization.py#L28)

```python
foreground_mask = volume != 0
foreground = volume[foreground_mask]
if foreground.size:
    low, high = np.percentile(foreground, [1, 99])
    volume = np.clip((volume - low) / max(float(high - low), 1e-6), 0, 1)
    volume[~foreground_mask] = 0
```

### 6.3 El generador del cubo: [`build_cache`](../src/t5_ssl/data/cubes.py#L79)

```python
HIPPOCAMPUS_LABELS = {"left": 17, "right": 53}      #  ← etiquetas aseg de FreeSurfer
def extract_size(size: int) -> int:
    return round(1.2 * size)                         #  ← 32 → se guardan cubos de 38³
# pasada 1: centroide de cada hipocampo, solo con sesiones de train
for side, label in HIPPOCAMPUS_LABELS.items():
    voxels = np.argwhere(roi == label)
    if len(voxels):
        centroids[side].append(voxels.mean(axis=0))
# ...
starts = {side: [_cube_start(centers[side][a], extract, int(low[a]), int(high[a]))
                 for a in range(3)] for side in HIPPOCAMPUS_LABELS}
# pasada 2: el mismo recorte en todas las sesiones; el derecho se espeja
cube = volume[s[0]:s[0] + extract, s[1]:s[1] + extract, s[2]:s[2] + extract]
if side == "right":
    cube = np.flip(cube, axis=LR_AXIS)
```

### 6.4 Las augmentations: [`_make_view`](../src/t5_ssl/data/views3d.py#L153) y [`AUG_RECIPES`](../src/t5_ssl/recipes.py#L419)

Cada muestra del SSL son dos vistas del mismo cubo.

```python
def __call__(self, cube):
    return self._make_view(cube), self._make_view(cube), *locals_

def _make_view(self, cube, size=None, side_range=None):
    if self.torchio_transform is not None:
        cube = self.torchio_transform(cube)          #  ← receta noise (ruido TorchIO)
    side = random.randint(round(side_range[0] * extract), round(side_range[1] * extract))
    o = ([(extract - side) // 2] * 3 if self.centered_crop
         else [random.randint(0, extract - side) for _ in range(3)])
    view = cube[:, o[0]:o[0] + side, o[1]:o[1] + side, o[2]:o[2] + side]
    view = F.interpolate(view[None], size=(size,) * 3, mode="trilinear",
                         align_corners=False)[0]     #  ← sub-cubo llevado a 32³
    if random.random() < self.lr_swap_p:  # anatomical left-right flip of the head
        view = swap_hemispheres(view)
    if self.degrees > 0:
        # ...  F.affine_grid + F.grid_sample      #  ← rotación ±degrees en los 3 ejes
    return self._photometric(view)               #  ← blur, escala de intensidad, ruido, clamp [0, 1]

# recetas (recipes.py)
_GEO = {"side_range": [EVAL, 0.92], "centered_crop": False, "affine_degrees": 5.0}
"noise": {"torchio": _tio("noise")},              #  ← RandomNoise, std 0–0,215
"elastic_tio_gpu": {"tio_gpu_elastic": {...}},    #  ← deformación elástica en GPU (DINOv2)
"geo": dict(_GEO),
```

### 6.5 El backbone y sus pesos: [`ConvNeXt3DBackbone`](../src/t5_ssl/models/backbones/convnext3d.py#L25) e [`inflate_conv`](../src/t5_ssl/models/backbones/inflate3d.py#L29)

```python
base = getattr(models, variant)(weights="DEFAULT" if self.weights == "in1k" else None)
base.features[0][0] = inflate_conv(base.features[0][0], in_channels)  #  ← stem: RGB → 2 canales
inflate_module(base.features)                                         #  ← el resto: 2D → 3D
self.features = base.features
self.avgpool = nn.AdaptiveAvgPool3d(1)

def forward(self, x):                                #  ← (B, 2, 32, 32, 32) → (B, 768)
    return torch.flatten(self.avgpool(self.features(x)), 1)

# inflate_conv: cada filtro k×k se repite k veces en profundidad y se divide por k
weight = conv.weight.unsqueeze(2).repeat(1, 1, k, 1, 1) / k
if in_channels is not None and in_channels != conv.in_channels:
    weight = weight.sum(dim=1, keepdim=True).repeat(1, in_channels, 1, 1, 1) / in_channels
new.weight.copy_(weight)
```

### 6.6 Los proyectores y cabezas: [`MLPProjector`](../src/t5_ssl/models/heads/projector.py#L9), [`DINOHead`](../src/t5_ssl/models/heads/dino_head.py#L10), [`_head`](../src/t5_ssl/models/pretext_module.py#L154)

```python
# MLPProjector: VICReg 768→2048→2048→2048; BYOL proyector 768→4096→256 y predictor 256→4096→256
layers.append(nn.Linear(in_dim, hidden_dim, bias=has_bias))
layers.append(make_norm(hidden_dim))               #  ← BatchNorm1d
layers.append(act_cls())                           #  ← ReLU (+ Dropout 0,1 en el proyector de BYOL)
for _ in range(num_layers - 2):
    # ...  mismas capas ocultas
layers.append(nn.Linear(hidden_dim, out_dim, bias=True))

# DINOHead: MLP 768→2048→2048→256 y coseno contra 256 prototipos
x = self.mlp(x)
x = F.normalize(x.float(), dim=-1)
return F.linear(x, F.normalize(self.prototypes.float(), dim=-1))

# rotación: 768→2048→24 clases
nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
              nn.Linear(hidden, classes))
```

### 6.7 Las funciones de pérdida: [VICReg](../src/t5_ssl/losses/vicreg.py#L64), [BYOL](../src/t5_ssl/losses/byol.py#L10), [DINOv2](../src/t5_ssl/losses/dinov2.py#L97), [rotación](../src/t5_ssl/models/pretext_module.py#L236)

```python
# VICReg
return F.mse_loss(z1, z2)                                    #  ← invarianza
std = torch.sqrt(torch.var(z, dim=0, unbiased=False) + self.eps)
return torch.mean(F.relu(self.gamma - std))                  #  ← varianza (cada vista)
cov = (z_centered.T @ z_centered) / (batch_size - 1)
return torch.sum(cov_off_diag**2) / num_features             #  ← covarianza (cada vista)
total_loss = (self.sim_coeff * sim_loss + self.var_coeff * var_loss + self.cov_coeff * cov_loss)

# BYOL
p1 = F.normalize(prediction_1.float(), dim=-1)
t2 = F.normalize(target_2.detach().float(), dim=-1)
loss_12 = 2 - 2 * (p1 * t2).sum(dim=-1).mean()               #  ← y lo mismo de 2 a 1
total = (loss_12 + loss_21) / 2

# DINOv2
return F.softmax((logits.float() - center) / self.teacher_temp, dim=-1)       #  ← profesor
return -(teacher_probs * F.log_softmax(student.float() / self.student_temp, dim=-1)).sum(-1)
total = dino + self.ibot_weight * ibot + self.koleo_weight * spread           #  ← iBOT = 0 con CNN

# rotación: el cubo se gira con 1 de 24 rotaciones y la red adivina cuál
logits = head(self.backbone(xt)).float()
return F.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)
```

### 6.8 Un paso de entrenamiento y la copia lenta: [BYOL](../src/t5_ssl/models/byol_module.py#L74), [VICReg](../src/t5_ssl/models/vicreg_module.py#L69), [DINOv2](../src/t5_ssl/models/dinov2_module.py#L172), [`_ema_update`](../src/t5_ssl/models/ssl_module.py#L400)

```python
# BYOL
x1, x2 = images[:2]
p1 = self.predictor(self.projector(self.backbone(x1)))
p2 = self.predictor(self.projector(self.backbone(x2)))
with torch.no_grad():
    t1 = self.target_projector(self.target_backbone(x1))
    t2 = self.target_projector(self.target_backbone(x2))
loss, metrics = self.loss_fn(p1, p2, t1, t2)
# después de cada paso del optimizador: target ← EMA del online, momentum 0,996 → 1
momentum = 1 - (1 - self.ema_base) * (math.cos(math.pi * progress) + 1) / 2
self._ema_update([(self.backbone, self.target_backbone),
                  (self.projector, self.target_projector)], momentum)
torch._foreach_lerp_(targets, sources, 1 - momentum)   #  ← target = m·target + (1 − m)·online

# VICReg
h1 = self.backbone(x1)
z1 = self.projector(h1)                                #  ← lo mismo con x2
total_loss, metrics = self.loss_fn(z1, z2, h1, h2, queue=queue)

# DINOv2: alumno = backbone + proyector; profesor = sus copias EMA
student_cls = [self.projector(cls) for cls in backbone_cls]
teacher_cls = [self.teacher_projector(self.teacher_backbone(image)) for image in globals_]
```

### 6.9 Qué se guarda y la sonda: [`evaluated_encoder`](../train.py#L415), [`save_artifacts`](../train.py#L480), [`make_probe`](../src/t5_ssl/evaluation/protocol_v2.py#L277), [`age_matched_subset`](../src/t5_ssl/evaluation/protocol_v2.py#L401)

```python
def evaluated_encoder(model: str) -> str:
    return "teacher_backbone" if model == "dinov2" else "backbone"
# encoder.pt = el encoder evaluado, en fp16
state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
         for k, v in encoder.state_dict().items()}
torch.save({"overrides": overrides, "role": role, "state": state}, exp_dir / "encoder.pt")

# la sonda: estandarizar + regresión logística balanceada, C por log-loss en 3 folds internos
return make_pipeline(StandardScaler(), LogisticRegressionCV(
    Cs=list(cs), cv=StratifiedKFold(3, shuffle=True, random_state=0), scoring="neg_log_loss",
    class_weight="balanced", max_iter=5000))
# test emparejado: cada AD con hasta 2 HC a ≤2,5 años
best = min(free, key=lambda j: abs(ages[subjects[j]] - ages[subjects[i]]), default=None)
if best is not None and abs(ages[subjects[best]] - ages[subjects[i]]) <= caliper:
    keep += [i, best]
```

---

# Anexos

## A. Resultados finales (200 épocas)

El veredicto se lee en los **5 tests unidos: 880 sujetos, 203 AD**. Esa regla se fijó antes de
ver los resultados. La métrica principal es el **AUROC del test emparejado por edad** (527
sujetos), donde la edad sola da ~0,50. Las tablas de los tres splits están en
[`REPORT.md`](../campaign_ssl3d_runpod/epochs200/final/REPORT.md).

| Modelo | Test AUROC | Test AUPR | Test F1-macro | Emp. AUROC | Emp. AUPR | Emp. F1-macro |
|---|---|---|---|---|---|---|
| sin SSL | 0.825 | 0.542 | 0.725 | 0.742 | 0.602 | 0.687 |
| Supervisado (media de 3 semillas) | 0.821 | 0.572 | 0.729 | 0.758 | 0.628 | 0.692 |
| VICReg | 0.836 | 0.605 | 0.742 | 0.750 | 0.639 | 0.698 |
| BYOL | 0.862 | 0.605 | 0.744 | **0.774** | 0.635 | 0.701 |
| DINOv2 | 0.834 | 0.598 | 0.738 | 0.755 | 0.634 | 0.686 |
| Rotación | 0.845 | 0.590 | 0.726 | 0.770 | 0.636 | 0.687 |

**Lectura:** en el AUROC emparejado sólo BYOL supera con certeza a sin SSL (+0,031, IC 95 %
[+0,004, +0,058]), bajo la meta de +0,05. Ninguno supera con certeza al supervisado.
200 épocas rinden lo mismo que 50.

**AUROC, AUPR y F1-macro en barras** (test de 880 sujetos y CV). Las figuras las hace
[`plot_epochs200_metrics.py`](../scripts/5_reports/plot_epochs200_metrics.py).
El supervisado no tiene corrida a 200 épocas: se entrenó con un tope de 50 épocas y early
stopping, y la época elegida fue entre la 3 y la 24.

![AUROC, AUPR y F1-macro: test y CV](../campaign_ssl3d_runpod/epochs200/final/metricas/metricas_outer5.png)

![diferencias por métrica](../campaign_ssl3d_runpod/epochs200/final/metricas/deltas_outer5.png)

![los tres splits de la prueba final](figures_guia/splits.png)

## B. Curvas de entrenamiento de cada modelo

Pliegue 0, 200 épocas (corrida `ep200_f0`). En cada figura:
- los primeros paneles son los términos de la pérdida en train, en 120 sujetos de train y en 60 de validación;
- el último es la sonda (media de AUROC, AUPR y F1) en las épocas 50, 100, 150 y 200;
- la zona gris es el calentamiento del lr.

![VICReg](../campaign_ssl3d_runpod/figures/ep200_curvas_vicreg.png)

![BYOL](../campaign_ssl3d_runpod/figures/ep200_curvas_byol.png)

![DINOv2](../campaign_ssl3d_runpod/figures/ep200_curvas_dino.png)

![Rotación](../campaign_ssl3d_runpod/figures/ep200_curvas_pretext.png)

## C. Frente al trabajo anterior (informe EL7006)

EL7006 (2025) usó cortes 2D, ResNet-18 y ViT-S, y un test con ~50 % de AD. Son metodologías
distintas, así que esta es una comparación gruesa. Sus figuras van recortadas del informe tal cual.

![métricas vs EL7006](../campaign_ssl3d_runpod/epochs200/final/el7006/metricas_vs_el7006.png)

![t-SNE vs EL7006](../campaign_ssl3d_runpod/epochs200/final/el7006/tsne_vs_el7006.png)

![curvas vs EL7006](../campaign_ssl3d_runpod/epochs200/final/el7006/curvas_vs_el7006.png)

## D. Cómo se saca cada métrica

- **Sonda:** estandarización + regresión logística balanceada, con C elegido por validación interna. Se entrena sólo con los sujetos etiquetados emparejados por edad.
- **AUROC:** probabilidad de que un AD al azar tenga un puntaje mayor que un HC al azar.
- **AUPR:** precisión media; el azar es 0,23.
- **F1-macro:** media del F1 de AD y del de HC, con el umbral elegido en la CV.
- **AUROC emparejado:** sólo sobre test donde cada AD queda con hasta 2 HC de su edad (≤ 2,5 años).
- **5 tests unidos:** cada pliegue puntúa su propio test con su propio SSL y su propia sonda. Las 880 predicciones se juntan.
- **Δ [IC 95 %]:** bootstrap pareado sobre los sujetos del test, 2000 re-muestreos. Es significativo si el intervalo no toca el 0.
- **t-SNE:** 472 sujetos del pliegue 0, PCA a 50 dimensiones y t-SNE. El color se pinta después; el mapa no usa etiquetas.

## E. Literatura: el SSL casi no gana

| Estudio | Hallazgo | Enlace |
|---|---|---|
| **Dyrba et al. 2021** (compara directo con el volumen hipocampal) | Una CNN 3D supervisada saca un AUC casi igual al del volumen hipocampal: *"limited value of using CNN models instead of traditional volumetric markers"* | <https://doi.org/10.1186/s13195-021-00924-2> |
| **Reynolds et al. 2026** | Con 32 131 sujetos de preentrenamiento, los volúmenes de FreeSurfer superan a todo SSL genérico (SimCLR, Barlow Twins, etc.) | <https://arxiv.org/abs/2601.16467> |
| Fedorov et al. 2024 | En OASIS-3, con encoder congelado: SSL 0,840 contra supervisado 0,862 | <https://arxiv.org/abs/2209.02876> |
| Gryshchuk et al. 2025 | NNCLR con ConvNeXt-T: "comparable" al supervisado | <https://doi.org/10.3389/fninf.2025.1527582> |
| Dufumier et al. 2021 | SimCLR ≈ entrenar desde cero | <https://arxiv.org/abs/2106.08808> |
| Schulz et al. 2020 | En MRI cerebral, los modelos lineales rinden como el deep learning | <https://doi.org/10.1038/s41467-020-18037-z> |
| AnatCL, Barbano et al. 2024 (positivo) | Gana, pero preentrena con la edad y medidas de FreeSurfer | <https://arxiv.org/abs/2408.07079> |
