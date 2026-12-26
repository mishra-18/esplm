import serial
from transformers import AutoTokenizer

PORT = "COM3"
BAUD = 115200

TOKENIZER_DIR = "StentorLabs/Stentor3-20M"
MAX_PROMPT_TOKENS = 96  # 128 KV slots - 32 generation slots

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, trust_remote_code=True)
eos_id = tokenizer.eos_token_id
def read_esp(ser, beginning):
    line = ser.readline().decode(errors="replace").strip()
    if line.startswith("TOK "):
        token_id = int(line.split()[1])
        text = tokenizer.decode([token_id], skip_special_tokens=True)
        print(text.strip(), end="", flush=True) if beginning else print(text, end="", flush=True)
    return line

if eos_id is None:
    raise ValueError("Tokenizer has no EOS token ID")

with serial.Serial(PORT, BAUD, timeout=2) as ser:
    print("Connected to ESP32")

    while True:
        prompt = input("\nYou: ").strip()
        if prompt.lower() in ("exit", "quit"):
            break
        if not prompt:
            continue

        prompt_ids = tokenizer.encode(prompt)

        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            print("Prompt too long")
            continue

        command = f"RUN {eos_id} " + " ".join(map(str, prompt_ids)) + "\n"
        ser.write(command.encode())
        ser.flush()

        beginning = True
        print("Bot:", end="", flush=True)
        while True:
            line = read_esp(ser, beginning=beginning)
            beginning = False

            if line.startswith("STATS "):
                print(f"\n{line}")

            elif line.startswith("ERR"):
                print(f"\n{line}")
            
            elif line == "END":
                break
