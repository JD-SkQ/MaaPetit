import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { explorationFeatures, normalizeExplorationSettings } from '@/types/exploration';
import type { ProjectInterface, SelectedTask } from '@/types/interface';
import { generateTaskPipelineOverride } from '@/utils/pipelineOverride';

const fragment = JSON.parse(readFileSync(new URL('../../tasks/Exploration.json', import.meta.url), 'utf8'));
const project: ProjectInterface = {
  interface_version: 2,
  name: 'MaaPetit',
  controller: [{ name: 'petit_windows', type: 'Win32' }],
  resource: [{ name: 'default', path: ['./resource'] }],
  ...fragment,
  task: [{
    name: 'exploration',
    entry: 'MaaPetit_Exploration',
    option: explorationFeatures.map(({ key }) => key),
  }],
};

describe('resident rhythm challenge', () => {
  it('keeps recognition mode out of the list of independent assists', () => {
    const settings = normalizeExplorationSettings();
    expect(settings.AssistRhythm).toBe(false);
    expect(settings).not.toHaveProperty('AssistRhythmMode');
  });

  it.each([
    { enabled: true, mode: undefined, audio: false },
    { enabled: true, mode: 'vision', audio: false },
    { enabled: true, mode: 'audio', audio: true },
    { enabled: true, mode: 'unknown', audio: false },
    { enabled: false, mode: 'audio', audio: false },
  ])('resolves enabled=$enabled and mode=$mode to audio=$audio', ({ enabled, mode, audio }) => {
    const task: SelectedTask = {
      id: 'assist', taskName: 'exploration', enabled: true, expanded: false,
      optionValues: { AssistRhythm: { type: 'switch', value: enabled } },
    };
    const options: SelectedTask['optionValues'] = {};
    if (mode) options.AssistRhythmMode = { type: 'select', caseName: mode };
    const overrides = generateTaskPipelineOverride(task, project, 'petit_windows', 'default', options);
    const nodes = Object.assign({}, ...JSON.parse(overrides));
    expect(nodes.MaaPetit_Assist_Rhythm.custom_action_param.value).toBe(enabled);
    expect(nodes.MaaPetit_Assist_Rhythm_Audio.custom_action_param.value).toBe(audio);
  });
});
