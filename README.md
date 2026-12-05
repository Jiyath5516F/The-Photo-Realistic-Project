# The Photo Realistic Project

Photoreal **labPBR 1.3** textures for Minecraft Java Edition, built from real photo-scans, plus the earlier Bedrock packs.

## Downloads

**Download page: https://jiyath5516f.github.io/The-Photo-Realistic-Project/**

Pick a resolution (4K, 2K, 1K, 512 or 256) and the page builds one ready-to-use zip from this repository in your browser. Chrome and Edge stream it straight to disk, which handles the 5 GB 4K pack. Other browsers are fine up to 1K.

Each resolution can also be downloaded **in parts** of up to 100 textures each. A part holds those textures with their `_n`/`_s` maps, plus the models and blockstates they need, so every part is a complete pack you can try on its own. Blocks that use each other's textures (for example the crafting table and the oak planks) always stay in the same part. Load several parts at once to combine them.

The site also has:
- **[Pack builder](https://jiyath5516f.github.io/The-Photo-Realistic-Project/builder.html):** pick any finished blocks, choose a resolution for the pack and, if you like, a different one for single blocks, then download one zip with only those textures, their material maps and the models they need.
- **[Block list](https://jiyath5516f.github.io/The-Photo-Realistic-Project/blocks.html):** every block in the latest Minecraft, marked **Done** when all its textures are in the pack or **Cooking** when they are still to come. `tools/gen_catalog.py` builds it (and the builder's data) from the vanilla block models and this repository.

If the page isn't live, download [`docs/index.html`](docs/index.html) and open it in Chrome or Edge. It works the same from your computer.

To get one resolution with Git instead:
```
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/Jiyath5516F/The-Photo-Realistic-Project.git photoreal
cd photoreal
git sparse-checkout set java/1K
git checkout main
```

## Folders

| Folder | What it is |
|---|---|
| `java/4K`, `java/2K`, `java/1K`, `java/512`, `java/256` | Ready-to-use Java resource packs. Copy one folder into `.minecraft/resourcepacks` |
| `bedrock/` | Earlier Bedrock packs for oak planks (v1 procedural, v2 photo, v3 photoreal) |
| `docs/` | The download page, and `parts.json` (made by `tools/gen_parts.py`) listing each part |
| `tools/` | Every generator script, the preview renderers, `sources.json` and `fetch_sources.py` |
| `previews/` | Renders and lit contact sheets |

`tools/swamp_preview` renders the mangrove swamp scene and the wet-mud close-up with three.js. `tools/mob_preview` renders the mobs from the vanilla box-UV layout, which is a quick way to check textures without starting the game.

Every Java resolution comes from the same 4096 build. Each smaller size is filtered down from the one above.

## Blocks

- **Oak set:** planks (5 random variations), log, log top, stripped log and top, leaves, door, trapdoor
- **Crafting table:** 5 random variations, each with a top and 4 different sides (knives, shears, leather). Bottom is oak planks
- **Ground:** grass block (top and side), dirt, sand, gravel, clay, snow, farmland (dry and moist)
- **Stone:** stone, cobblestone, mossy cobblestone (the same cobblestone with real moss grown into the joints), andesite, diorite, granite, deepslate (and top), cobbled deepslate, sandstone (side, top, bottom), obsidian, stone bricks, smooth stone (and slab side), bricks
- **Ores:** all 8 in stone and deepslate versions, rebuilt as real geology: coal seams with glassy fracture faces, rusty iron nodules with hematite specks, malachite and azurite copper, gold in quartz veins, cinnabar redstone (faint glow), lazurite lapis with calcite and pyrite, octahedral diamond crystals, hexagonal emerald crystals in calcite
- **Storage:** iron, gold, copper, diamond, emerald, lapis, redstone and coal blocks; raw iron, raw gold and raw copper blocks
- **Utility:** furnace (front, lit front, side, top), bookshelf, chest (single and double), ladder, glass
- **More blocks:** hay bale, the spruce set (planks, log, stripped log, leaves), all 16 wool colours
- **Dark oak, jungle and acacia sets:** planks, log, log top, stripped log and top, leaves (oak-shaped for dark oak, broad drip-tip leaves for jungle, small leaflets for acacia)
- **Stonework:** polished andesite, diorite and granite; mossy, cracked and chiseled stone bricks (the same bricks as stone bricks); deepslate bricks and tiles (and cracked versions), polished and chiseled deepslate; tuff; terracotta
- **More ground:** coarse dirt, podzol (top and side), rooted dirt, mud (with wet puddles), packed mud (with straw), mud bricks, red sand, dirt path (top and side), moss block
- **Sandstones:** cut and chiseled sandstone; red sandstone (side, top, bottom), cut and chiseled red sandstone
- **Mangrove set:** planks, log, log top, stripped log and top, leaves, roots (side and top, cut-out), muddy roots (side and top), door, trapdoor, propagule (planted and hanging, painted to the vanilla model layouts) and the propagule item
- **Swamp:** wet mud (rebuilt: glossy wet soil with real water standing in the hollows, water F0 and near-mirror smoothness), lily pad (with water beads), vine, blue orchid, sugar cane (block and item), red and brown mushrooms, frogspawn. Lily pad, vine and sugar cane are full colour with untinted models
- **Copper:** exposed, weathered and oxidized copper with real verdigris growing from the hollows, and cut copper in all four stages
- **Nether:** netherrack, nether bricks, magma (glowing cracks), glowstone, quartz block, soul sand, basalt, crying obsidian (glowing tears), shroomlight
- **Ice and crystals:** ice (translucent), packed ice, blue ice, amethyst block, budding amethyst
- **More:** pumpkin, carved pumpkin, jack o'lantern (glowing face), bone block, sponge and wet sponge, end stone, TNT, redstone lamp (off and on)
- **Birch and cherry sets:** planks, log (white birch bark with black marks; dark cherry bark with pale lenticels), log top, stripped log and top, leaves (cherry leaves are pink blossom)
- **Colours:** all 16 concrete colours (smooth cast concrete with small air holes) and all 16 terracotta colours
- **Stones and more:** calcite, dripstone block, smooth basalt, blackstone (and top), honeycomb block (wax cells, some full of honey, some capped), melon (side and top)
- **Concrete powder:** all 16 colours (fine dry powder with caked lumps and loose grains)
- **Nether woods and fungus:** crimson and warped stems (fibrous, with coloured veins), stem tops, stripped stems and tops, planks; crimson and warped nylium (top and side); nether wart and warped wart blocks; red nether bricks, cracked nether bricks
- **Ocean, End and quartz:** prismarine, prismarine bricks, dark prismarine, sea lantern (glowing crystal core); purpur block, purpur pillar (side and top), end stone bricks; quartz bricks, quartz pillar (side and top)
- **Stone and metal:** polished basalt (side and top), polished blackstone, polished blackstone bricks (and cracked), gilded blackstone (real gold), polished tuff, lodestone (magnetite with iron filings), cinnabar, polished cinnabar, cinnabar bricks, sulfur, polished sulfur, potent sulfur, resin block and resin bricks, ancient debris (side and top), netherite block
- **Pale oak, poplar and bamboo sets:** pale oak log, log top, stripped log and top, planks, leaves; poplar log, log top, planks and autumn leaves (orange, red, yellow); bamboo block, stripped bamboo block (side and top), bamboo planks, bamboo mosaic
- **Fungi, slime and more:** red and brown mushroom blocks, mushroom stem and inside, mycelium (top and side), snowy grass side, pale moss block, powder snow, slime block and honey block (translucent), dried kelp block (tied with twine), sculk
- **Coral and froglights:** tube, brain, bubble, fire and horn coral blocks, live (wet, coloured, each with its own growth form) and dead (chalky, silted); ochre, verdant and pearlescent froglights (side and top, glowing jelly)
- **Rock, ice and glass:** nether gold ore (native gold nuggets), nether quartz ore, bedrock, soul soil, tuff bricks, sulfur bricks, reinforced deepslate (side, top, bottom), frosted ice in all 4 stages and tinted glass (translucent), heavy core, spawner cage, cactus (side, top, cut bottom)
- **Wood blocks:** target (painted straw), note block, jukebox (side and top), barrel (continuous staves with iron hoops; side, top, open top, bottom), bee nest and beehive (with honey-dripping fronts), composter (side, top, bottom, compost and bone meal)
- **Workstations:** smithing table (iron top, hammer and tongs), fletching table (feathers and arrows), cartography table (pinned maps and a brass compass), loom (warp threads and cloth)
- **Machines:** smoker and blast furnace (front, lit front, side, top), dispenser and dropper fronts (and vertical fronts), observer (front, side, top, back off and on), piston (side, top, sticky top, bottom, inner), cauldron (side, top, bottom, inside)
- **Plants (3D models):** short grass and tall grass made from real photographed blades, carrot crop in 4 growth stages with fuller multi-plane models, carrot item, wildflowers
- **Mobs:**
  - Zombie: rotting skin with real leather-scan pores, torn denim shirt and trousers, sunken cloudy eyes
  - Skeleton: aged ivory bone with sutures, irregular sockets, missing teeth, rib cage
  - Sheep: real curly fleece wool (with the 1.21.5+ `sheep_wool` and undercoat names), short-haired face, horizontal pupils, hooves
  - Iron golem: weathered pale iron with riveted seams, rust spots and ivy, plus crack overlays

  These are painted onto the vanilla entity UV layouts. Entity textures are as wide as the pack resolution (zombie 1024×1024 and sheep 1024×512 in the 1K pack)
- **Light sources:** torch and wall torch, lantern and hanging lantern, with new 3D models and inventory icons rendered from those models

## Material format (labPBR 1.3)

- `_n` texture: RG holds the normal map (DirectX, green points down). B holds material AO. A holds height for parallax (lowest value 1).
- `_s` texture:
  - R holds perceptual smoothness.
  - G holds F0. 10 means 4%, used for wood, soil and leather. Gem values: 44 for diamond (index 2.42). 255 marks a metal, which uses the albedo as its reflectance (steel, gold, copper, brass).
  - B holds porosity (sand and soil 64, wood 12, stone 6–10, metal 0), or subsurface scattering (65 and up) for leaves, grass blades, snow and horn.
  - A holds emission: flames, embers, lantern panes, redstone and the lit furnace. 255 means no emission.
- Heights use real millimetre depths, exaggerated 2×. The full parallax depth (0.25 block) equals 125 mm.

## How it was made

- **Photo-scans:** wood, bark, leather, rust, rock, soil, grass, sand, snow and bricks come from photo-scans.
- **Built from real pieces:** some layouts are cut from real scans. The oak planks use real boards, with end joints made from real gaps. Stone bricks are cut from the stone scan. The log end grain remaps real oak grain into growth rings.
- **Generated:** flames, ore crystals, gems, metal plates and tool shapes are generated, using physically based materials.
- **Biome tint:** grass and leaves are full colour, so their models no longer use biome tint.

## Rebuilding

```
cd tools
python3 fetch_sources.py                 # downloads the CC0 scans into tools/sources (several GB)
# set common.DL to tools/sources, then:
VN=4096 bash generators/build_hires.sh   # writes hires/4096, then mips 2048..256
python3 generators/assemble_java.py ...  # builds the java/<res> pack folders
```

Requirements: Python 3, numpy, scipy and Pillow. The previews also need Node.js, Playwright and three.js.

## Credits

All photo-scans are **CC0** from [Poly Haven](https://polyhaven.com). `tools/sources.json` lists every asset used.
