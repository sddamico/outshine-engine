# Third-party text in the recorded sessions

`docs/comparison/turns.jsonl.xz`, `docs/comparison/turns-rendered.jsonl.xz`, `tests/fixtures/replies.json` and
`tests/fixtures/tool_conversation.txt` hold recorded sessions and prompts with text of the projects below. The
engine contains none of this but three lines of the chat template, and `jinja/chats_tests.blood` has wording of the
template. [NOTICE](NOTICE) lists the code it adapts, and `package.lock` lists the libraries it
links.

- [sqlfmt](https://github.com/tconbeer/sqlfmt), Copyright 2021 Ted Conbeer, under the [Apache License 2.0](LICENSE)
- [DeepSWE](https://github.com/datacurve-ai/deep-swe), Datacurve's text of the two tasks, under the [Apache License 2.0](LICENSE)
- The chat template of [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), by Meta, under the [Apache License 2.0](LICENSE)
- [termenv](https://github.com/muesli/termenv), Copyright (c) 2019 Christian Muehlhaeuser, and [uniseg](https://github.com/rivo/uniseg), Copyright (c) 2019 Oliver Kuederle, both under the MIT License:

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
