
import os
from dotenv import load_dotenv
from exa_py import Exa

load_dotenv()

api_key = os.getenv("EXA_API_KEY")

if not api_key:
    print("Exa API key is missing.")
else:
    try:
        exa = Exa(api_key=api_key)

        result = exa.search(
            "Latest Tencent financial news",
            num_results=3
        )

        print("Exa connection successful!")

        for item in result.results:
            print("Title:", item.title)
            print("URL:", item.url)

    except Exception as e:
        print("Exa connection failed:", e)
