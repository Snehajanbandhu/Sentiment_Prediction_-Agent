
import os
from dotenv import load_dotenv
from apify_client import ApifyClient

load_dotenv()

token = os.getenv("APIFY_API_TOKEN")

if not token:
    print("Apify API token is missing.")
else:
    client = ApifyClient(token)

    try:
        user = client.user().get()
        print("Apify connection successful!")
        print("Account information retrieved.")
    except Exception as e:
        print("Apify connection failed:", e)
