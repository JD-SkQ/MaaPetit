# Resident Assist (11 Items)

When you are playing *Petit Planet* manually instead of running a task queue, switch on **Resident Assist** on the right-hand **Petit Planet · Quick Assist** card to let lightweight helpers handle repetitive prompts in the background.

![Expanded Resident Assist configuration panel](../../../images/resident-assist.png)

## Master Toggle & Manager

- **Instant Hotkey Control**: Toggle all selected helpers at once with the master switch on the card or the global hotkey (default **`F9`**). Under **Settings -> Hotkeys -> Toggle Resident Assist**, you can rebind it to any keyboard key, modifier combination, or mouse button (`Mouse Side 1 (MouseX1)`, `Mouse Side 2 (MouseX2)`, or `Middle Click (MouseMiddle)`).
- **Automatic Queue Yielding**: Resident Assist pauses automatically whenever you start a task queue and resumes as soon as the queue stops.
- **Coalesced Low-Overhead Polling**: Click **Manage** on the Resident Assist card to open **Resident Assist Manager**. All **11** switches are grouped into **Exploration & Interaction**, **Gathering & Activities**, and **UI Auto-Claim**, sharing a single capture loop so idle CPU overhead stays minimal. Toggling any item saves immediately.

## All 11 Resident Assist Features

| Feature | Group | Default | Behavior |
| --- | --- | --- | --- |
| **Auto-Dialogue** | Exploration & Interaction | Enabled | Switches to high-frequency polling when dialogue opens, presses the advance key, handles choice pills per your strategy, and returns to low-frequency idle polling once dialogue closes |
| **Auto-Pickup** | Exploration & Interaction | Disabled | Presses the Interact key on enabled `[F]` prompts for drops, weeds, shells, dew, flowers, or mature crops without talking to Neighbors or triggering furniture |
| **Auto-Jump** | Exploration & Interaction | Disabled | Presses `Space` when the yellow jump indicator appears on the right near low obstacles or bushes |
| **Auto-Eat Food** | Exploration & Interaction | Disabled | Presses `Z` when bottom-right stamina reaches `0` (or the no-stamina tool toast appears) and quick-slot food is equipped; skips safely when blocked or during a fish bite |
| **Auto-Reel Fishing** | Gathering & Activities | Disabled | Watches for the bite icon after you cast manually, holds Left Mouse Button to reel with high-duty red-line anti-snap control, logs catches (including Radiant fish) to the Fishing Report, and releases once landed |
| **Auto-Clamming** | Gathering & Activities | Disabled | Left-clicks automatically when holding Clamming Tongs and the yellow capture icon pops up |
| **Auto-Bug Catching** | Gathering & Activities | Disabled | Left-clicks automatically when holding a Bug Net and the yellow butterfly capture icon pops up |
| **Auto-Rhythm Challenge** | Gathering & Activities | Disabled | Starts when the Alai Stage opening caption appears. Replays `A` / `D` / `W` using the game's sound cues when local templates are available, with visual recognition as the fallback |
| **Cooking Assist** | Gathering & Activities | Disabled | Activates only after starting cooking at a stove: presses `Esc` in stage 1 to skip the cutscene, rapidly clears stage 2 dish/mastery screens (including Great Success and Failed), and clicks a safe bottom blank area with cursor restoration on stage 3 *Item Obtained* so `Esc` never exits the stove menu |
| **Footprints Auto-Claim** | UI Auto-Claim | Disabled | Runs zero OCR during normal gameplay; when you open Loomi Footprints manually, flips through and claims completed *Permanent* milestones and *Daily* lap rewards, then leaves the page open |
| **Encyclopedia Auto-Claim** | UI Auto-Claim | Disabled | Runs zero OCR during normal gameplay; when you open Encyclopedia manually, switches tabs marked with orange gift badges and claims completed rewards and milestones, then leaves the page open |

### Rhythm Challenge audio recognition

On supported Windows versions, the opening caption starts audio capture for the game process. The remember cue starts recording key sounds and their offsets. The dance cue starts playback using those same offsets. Sound templates A, B, and C map to `A`, `D`, and `W`. The ending cue stops capture.

The default template directory is `%LOCALAPPDATA%\MaaPetit\rhythm_audio`. Set `MAAPETIT_RHYTHM_AUDIO_DIR` to use a different directory. Supply 16-bit PCM WAV files named `round.wav`, `action.wav`, `key_a.wav`, `key_b.wav`, `key_c.wav`, and `end.wav`. Use the pitch heard in the game for the remember cue (`round.wav`) and dance cue (`action.wav`). The optional `countdown_2.wav` helps restore a rest in charts with a shortened opening demonstration.

## Auto-Dialogue Choice Protection

Configure how **Auto-Dialogue** treats right-side choice pills under **Settings -> Task Settings -> Game Keybinds & Dialogue Assist**:

- **Auto-Dialogue Advance Key**: `F (Recommended)` (default), `Space`, or `Left Mouse Button`.
- **Auto-Dialogue Choice Strategy**:
  - `Auto-select first option (Recommended)` (default): Selects the top choice automatically during story dialogue.
  - `Auto-select only when a single option appears`: Advances single-option prompts and pauses on multi-branch choices.
  - `Pause when choices appear`: Stops pressing keys whenever any choice pill is visible.
- **Avoid Neighbor & Function Menus by Default** (`Enabled (Recommended)` by default): Pauses auto-selection whenever visible choices contain Neighbor or shop menu keywords (such as *Starsea Voyage*, *Galactic Bazaar*, *Chat*, *Gift*, *Outfits*, *Move House*, *Shop*, *Buy*, or *Goodbye*) so you stay in control of functional menus.
- **Dialogue Choice Exclusion Keywords (Blacklist)**: Enter optional space- or comma-separated keywords that should also pause auto-selection.

## Auto-Pickup Filter (3 Sub-Toggles & Lists)

Open **Settings -> Task Settings -> Auto-Pickup Filter** to control exactly which `[F]` prompts trigger **Auto-Pickup**:

| Option | Default | Effect |
| --- | --- | --- |
| **Standard Pickup (`[F] Pick up`)** | `Enabled (Recommended)` | Matches exact `[F] Pick up` prompts for ground drops, weeds, shells, dew, gift boxes, and wild flowers without fuzzy-matching snowballs or furniture |
| **Harvest Mature Crops (`[F] Harvest`)** | `Disabled` | Off by default so walking past decorative plots or `2x2` Dream King setups never plucks mature crops; turn on when harvesting fields |
| **Pick Up Snowballs (`[F] Pick Up Snowball`)** | `Disabled` | Off by default so snowy areas do not clog your backpack or interrupt sprinting |
| **Auto-Pickup Exclusion Keywords (Blacklist)** | Empty | Highest priority: skips interaction if the prompt contains any listed keyword (comma- or space-separated), overriding enabled sub-toggles and the whitelist |
| **Auto-Pickup Extra Trigger Keywords (Whitelist)** | Empty | Additional prompt words allowed to trigger Interact beyond the three sub-toggles above |

## Safe Auto-Eat Pre-Check

When **Auto-Eat Food** triggers at `0` stamina, MaaPetit first checks that no map, dialogue bubble, or modal popup is covering the HUD and never interrupts an active fishing bite or reeling cycle. If an overlay is open, it skips pressing `Z` without entering a long cooldown and retries cleanly once you return to the main screen.
