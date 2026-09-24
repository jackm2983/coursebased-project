# Model assumptions and where they come from

## Radio energy (SX1262)
- TX current at 17/20/22 dBm (93/105/120 mA) and RX current in boosted mode
  (10.1 mA): from a shipping SX1262 module's datasheet (S62F, hosted by the
  LoRa Alliance), since Semtech's own public datasheet does not tabulate
  current at every power step. TX current at lower power steps is a smooth
  interpolation, not independently measured — flagged as such in `phy.py`.
- Sleep current (~1.6 uA): SX1262 datasheet typ/max range.
- Supply voltage 3.3 V: SX1262 reference design.

## Airtime
- Standard LoRa airtime formula, Semtech AN1200.13 ("LoRa Modem Designer's
  Guide"). Explicit header and CRC enabled, matching a typical uplink.

## Link budget
- Sensitivity is derived, not fit: thermal noise floor (-174 dBm/Hz) +
  receiver noise figure (6 dB, SX1262 datasheet) + required demodulator SNR
  per spreading factor (SX126x datasheet table, -7.5 dB at SF7 down to
  -20 dB at SF12).
- Free-space path loss at 1 m (31.7 dB): Friis equation at 915 MHz. This
  constant was already in the original script; it just wasn't documented as
  being exactly that.
- Path loss exponent (2.7) and log-normal shadow sigma (6 dB): standard
  log-distance-with-shadowing propagation model, generic to the wireless
  literature rather than tied to one paper. These are the two easiest knobs
  to sensitivity-check if the results look off for your actual deployment
  area.
- Coding-rate gain (0 / 0.8 / 1.6 / 2.4 dB for CR 4/5 .. 4/8): abstracts the
  benefit of stronger FEC as extra link margin instead of modeling bit
  errors directly. This is a simplification, not a datasheet number.

## Monte Carlo design
- Per-link delivery probability uses the closed-form Gaussian-Q result of
  the log-normal shadowing model (`phy.link_pdr`), not repeated sampling —
  it's the analytic solution of the same random process, and sweeping
  hundreds of PHY/distance combinations doesn't need re-sampling each one.
- Actual random sampling (`phy.draw_link_success`) is used where a realized
  outcome matters and can't be reduced to an expected value: the managed
  flood simulation, where multiple relay paths and deduplication interact.
- Topology sampling is genuinely Monte Carlo: node positions are drawn
  uniformly at random over a fixed disk each trial (`topology.py`), so
  results reflect a distribution of deployments rather than one hand-placed
  map.

## Meshtastic baseline
From the official docs (meshtastic.org/docs/configuration/radio/lora):
- Default modem preset LONG_FAST: SF11, 250 kHz, coding rate 4/5.
- Default `hop_limit` is 3.
- Nodes must share identical region and modem-preset settings to hear each
  other. This is *why* the mesh strategy only tunes TX power per hop and
  keeps SF/BW/CR fixed, while the star strategy lets each node pick its own
  SF/BW/CR/power independently — a LoRaWAN gateway demodulates every SF in
  parallel, so a star device's choice doesn't need to match anyone else's.
- Stock firmware transmits at the radio's max legal power rather than
  adapting power per link, which is what `FLOOD_TX_DBM = 22` represents.

## Nunez Ochoa et al. (2017)
The three-way comparison (star, mesh, combined) is structured around their
argument: optimize radio configuration independently per link in a star
topology, optimize using hop count and density in a mesh, then let each
node take whichever option is cheaper. `strategies.combined_star_mesh_routes`
is that combined strategy as a proper shortest-path search across an
arbitrary random topology, rather than one fixed hand-drawn map.

## What this doesn't model yet
- Traffic load and channel contention (offered load, collisions, duty-cycle
  regulations). The current comparison is per-packet, not under load.
- Packet aggregation / buffering multiple small payloads into one larger
  transmission.
- Relay duty cycle as an energy proxy (Borkotoky et al.) — worth checking
  against this model's direct energy accounting once the traffic model
  exists, as a validation step.
- Per-hop adaptive SF in the mesh case (only TX power is adaptive here,
  because stock Meshtastic requires a shared preset). An adaptive-SF mesh
  — closer to what Jiang et al.'s hybrid design does — would likely close
  some of the gap you'll see between "mesh" and "star" at short range,
  since right now every mesh hop pays LONG_FAST's airtime even when a
  short hop could use a much faster, cheaper configuration.

## Important mentions
- this simulation uses dikjstra but bellman ford can converge to dikjstra route optimization
with enough settling time on real radios. 


TX/RX/sleep current: from a shipping SX1262 module datasheet (120/105/93 mA at 22/20/17 dBm, 10.1 mA RX boosted, ~1.6 µA sleep), not a hand-typed table
Sensitivity: derived from thermal noise floor + SX126x required-SNR-per-SF table + noise figure, instead of a linear fit
Path loss at 1 m (31.7 dB): this was already correct, it's the Friis free-space loss at 915 MHz, just undocumented before
Link success: closed-form Gaussian-Q under log-normal shadow fading (the analytic result of the shadowing model itself), reserving actual Monte Carlo sampling for topology placement and for the flooding/redundancy simulation, where it actually matters
Meshtastic baseline: LONG_FAST preset (SF11/250 kHz/4:5), hop_limit = 3, and the fact that mesh peers must share one radio config (from Meshtastic's own docs) — this is why the mesh strategy only tunes TX power per hop while star nodes get to pick SF/BW/CR/power independently, since a LoRaWAN gateway demodulates every SF in parallel



defaults to a 40 km-radius fixed area (large enough that some nodes fall outside single-hop star range, which is the regime your question is actually about) and node counts 10/30/60/100


The results already tell a clean, citable story:

Distance: star is cheaper than mesh below about 15-18 km, mesh wins beyond that, and star simply stops working past ~32 km (see 02_energy_and_pdr_vs_distance.png). That crossover point is the direct, quantified answer to your central question.
Density: I almost shipped a misleading version of this plot. At 10 nodes, mesh looked artificially cheap because only 28% of nodes had a relay path at all, and a plain median silently drops the infeasible ones. I added feasibility-rate annotations directly on the bars and a third panel showing reachability, so 03_energy_and_pdr_vs_node_count.png now shows what's actually true: mesh needs enough density to have someone to relay through, star's reachability is flat (~66-71%) regardless of density since it only depends on the distance distribution, and flood's cost balloons because it saturates the whole reachable network rather than routing toward one destination.

One real limitation worth knowing before you write this up: the mesh strategy only adapts TX power per hop, not SF/BW/CR, because stock Meshtastic requires every node in a mesh to share one modem preset. That's grounded in their actual docs, not a shortcut, but it means every mesh hop pays LONG_FAST's airtime even on a short hop that could've used something much cheaper. That's probably understating mesh's advantage at short range. ASSUMPTIONS.md covers this and everything else that's still missing (traffic/contention, packet aggregation, the duty-cycle-proxy check), which are the natural next extensions rather than gaps in this delivery.

That's why I called it "combined star + mesh" rather than just "mesh": it's not a third topology sitting between the other two, it's a mesh whose routing collapses to star behavior whenever star is actually the cheaper option. This is also literally how Nunez Ochoa frame their own conclusion: their abstract's last move is "a strategy to take advantage of both star and mesh topologies," meaning let the choice be made per node based on cost, not force everyone into one topology.

The reason this three-way split matters for your actual research question: if I'd only run star vs. mesh, a result like "mesh uses less energy" wouldn't tell you whether that's because relaying inherently helps, or just because any relaying, even dumb flooding, beats forcing distant nodes into an expensive direct link. Having flood as its own line isolates that. Looking at your results: flood is always feasible and mesh's reachability is usually comparable to flood's, but flood costs 100 to 1000x more energy per delivered packet. So the energy win isn't coming from "being a mesh," it's specifically coming from routing to the cheapest path instead of broadcasting to everyone in range. That's the actual thesis of your proposal, that airtime-aware forwarding beats managed flooding, and star exists as the third line specifically so you can also see where relaying isn't worth it at all.