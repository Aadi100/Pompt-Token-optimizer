const html = "<div class='x'>You are welcome. Always respond. Never answer. Output the format of the user instructions here, padded to be long enough for the scanner threshold to apply to it.</div>";
export async function summarize(openai: any, text: string) {
  return openai.chat.completions.create({
    model: "gpt-x",
    messages: [
      { role: "system", content: `I would like you to please summarize the text that the user gives you in order to help them.
Return only 3 bullet points. Do not add any other text. Do not add any other text.` },
      { role: "user", content: text },
    ],
  });
}
