import asyncio
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError
import pandas as pd
import time
import os
from playwright._impl._errors import Error as PlaywrightError  # Import Playwright Error type
import gc

# Parameters
BATCH_SIZE = 100  # Number of tweets per batch
MAX_CONCURRENT_REQUESTS = 5  # Max number of concurrent requests per batch
TWEET_TIMEOUT = 20  # Max waiting time for each tweet to load (in seconds)
DELAY_BETWEEN_REQUESTS = 0.5  # Delay between each tweet request within a batch (in seconds)
DELAY_BETWEEN_BATCHES = 60  # Delay after each batch completes (in seconds)
BATCH_TIMEOUT_ERROR_THRESHOLD = 50  # Adjusted threshold as per your suggestion
CONSECUTIVE_TIMEOUT_THRESHOLD = 30  # New threshold for consecutive timeout errors
MAX_BATCH_RESTARTS = 2  # Maximum allowed restarts for a single batch before stopping
PAUSE_AFTER_BATCHES = 10  # Number of batches after which to pause
PAUSE_DURATION = 0  # Duration of pause after PAUSE_AFTER_BATCHES batches (in seconds)

# Custom exception to signal batch retry
class BatchRetryException(Exception):
    pass

async def scrape_tweet(url: str, browser, semaphore) -> dict:
    """Asynchronously scrape a single tweet using Playwright."""
    async with semaphore:  # Use semaphore to limit concurrent requests
        _xhr_calls = []

        async def intercept_response(response):
            """Capture all background requests and save them"""
            if response.request.resource_type == "xhr":
                _xhr_calls.append(response)

        try:
            # Create a new context and page instance for each tweet URL
            context = await browser.new_context(viewport={"width": 1920, "height": 1080})
            page = await context.new_page()

            # Attach response interceptor
            page.on("response", intercept_response)

            start_time = time.time()

            # Go to the tweet URL and wait for the page to load
            await page.goto(url, timeout=TWEET_TIMEOUT * 1000)  # Set timeout to TWEET_TIMEOUT seconds

            # Check if tweet element is present
            await page.wait_for_selector("[data-testid='tweet']", timeout=TWEET_TIMEOUT * 1000)

            # Find all tweet background requests
            tweet_calls = [f for f in _xhr_calls if "TweetResultByRestId" in f.url]
            tweet_result = None
            for xhr in tweet_calls:
                data = await xhr.json()
                tweet_result = data['data']['tweetResult']['result']

            # Close the context and page
            await context.close()
            end_time = time.time()
            print(f"Successfully scraped tweet in {end_time - start_time:.2f} seconds: {url}")
            return tweet_result

        except PlaywrightTimeoutError:
            print(f"Timeout while trying to load URL or selector: {url}")
            await context.close()
            return {'error': 'timeout'}

        except (PlaywrightError, Exception) as e:
            print(f"Error while scraping URL {url}: {e}")
            await context.close()
            return {'error': 'unexpected_exception'}

async def parse_tweet_data(tweet_data):
    """Parse relevant tweet information asynchronously."""
    tweet_id = tweet_data.get('rest_id', None)
    tweet_text = tweet_data.get('legacy', {}).get('full_text', None)

    # Handle quoted tweet text, set to None if not available
    quoted_tweet_text = None
    if 'quoted_status_result' in tweet_data:
        quoted_tweet_text = tweet_data['quoted_status_result'].get('result', {}).get('legacy', {}).get('full_text', None)

    followers_count = tweet_data.get('core', {}).get('user_results', {}).get('result', {}).get('legacy', {}).get('followers_count', None)
    views_count = tweet_data.get('views', {}).get('count', None)
    favorite_count = tweet_data.get('legacy', {}).get('favorite_count', None)
    reply_count = tweet_data.get('legacy', {}).get('reply_count', None)
    quote_count = tweet_data.get('legacy', {}).get('quote_count', None)
    bookmark_count = tweet_data.get('legacy', {}).get('bookmark_count', None)

    return {
        'tweet_id': tweet_id,
        'tweet_text': tweet_text,
        'quoted_tweet_text': quoted_tweet_text,
        'user_followers_count': followers_count,
        'tweet_views_count': views_count,
        'tweet_favorite_count': favorite_count,
        'tweet_reply_count': reply_count,
        'tweet_quote_count': quote_count,
        'tweet_bookmark_count': bookmark_count
    }

async def scrape_tweets_in_batch(batch_urls: list, batch_number: int, output_folder: str):
    """Scrape tweets in a batch and save the results."""
    results = []
    successful_count, timeout_count, failed_count = 0, 0, 0
    consecutive_timeout_count = 0  # Variable to track consecutive timeout errors

    # Create semaphore inside the event loop to bind it to the current event loop
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

    browser = None  # Initialize browser variable for cleanup in case of exceptions

    try:
        async with async_playwright() as pw:
            # Start a new browser for each batch
            browser = await pw.chromium.launch(headless=True)

            start_time = time.time()  # Record the start time of the batch

            # Create a list of tasks for the batch
            tasks = [asyncio.create_task(scrape_tweet(url, browser, semaphore)) for url in batch_urls]

            # Run all tasks and collect results
            tweet_results = await asyncio.gather(*tasks, return_exceptions=True)

            # Process results after completion
            for url, tweet_data in zip(batch_urls, tweet_results):
                if isinstance(tweet_data, Exception):
                    print(f"Exception occurred while scraping URL {url}: {tweet_data}")
                    failed_count += 1
                    consecutive_timeout_count += 1  # Treat as timeout error
                elif 'error' in tweet_data and tweet_data['error'] == 'timeout':
                    timeout_count += 1
                    failed_count += 1
                    consecutive_timeout_count += 1  # Increase consecutive timeout count
                elif 'error' in tweet_data:
                    failed_count += 1
                    consecutive_timeout_count = 0  # Reset consecutive timeout count
                else:
                    parsed_data = await parse_tweet_data(tweet_data)
                    results.append(parsed_data)
                    successful_count += 1
                    consecutive_timeout_count = 0  # Reset consecutive timeout count

                # Check if consecutive timeout errors have reached the threshold
                if consecutive_timeout_count >= CONSECUTIVE_TIMEOUT_THRESHOLD:
                    print(f"Consecutive timeout errors reached {CONSECUTIVE_TIMEOUT_THRESHOLD}. Retrying batch {batch_number}...")
                    raise BatchRetryException()

            # Check if batch needs to be restarted based on total timeout error threshold
            if timeout_count >= BATCH_TIMEOUT_ERROR_THRESHOLD:
                print(f"Batch {batch_number} has {timeout_count} timeout errors, exceeding threshold of {BATCH_TIMEOUT_ERROR_THRESHOLD}. Retrying batch...")
                raise BatchRetryException()

    except BatchRetryException:
        # Close the browser before re-raising the exception
        if browser is not None:
            try:
                await browser.close()
            except Exception as e:
                print(f"Error while closing browser: {e}")
    # Run garbage collection to release resources
        gc.collect()
        # Re-raise the exception to be caught in the main function
        raise

    except Exception as e:
        print(f"Unhandled exception in batch {batch_number}: {e}")
        # Close the browser before exiting
        if browser is not None:
            try:
                await browser.close()
            except Exception as e:
                print(f"Error while closing browser: {e}")
    # Run garbage collection to release resources
        gc.collect()
        # Re-raise the exception to be handled in the main function
        raise

    else:
        # If no exceptions occurred, proceed to save results
        end_time = time.time()  # Record the end time of the batch
        elapsed_time = end_time - start_time
        minutes, seconds = divmod(elapsed_time, 60)
        print(f"Batch {batch_number} took {int(minutes)} minutes and {int(seconds)} seconds")

        # Save batch results to Excel file in the 'parsed_data' folder
        if results:
            df = pd.DataFrame(results)
            batch_filename = os.path.join(output_folder, f'parsed_tweet_data_batch_{batch_number}.xlsx')
            df.to_excel(batch_filename, index=False)
            print(f"Batch {batch_number} saved to {batch_filename}")
        else:
            print(f"No results to save for batch {batch_number}")

        # Output counts for this batch
        print(f"Successfully scraped {successful_count} tweets in batch {batch_number}")
        print(f"Timeout errors: {timeout_count}")
        print(f"Failed tweets: {failed_count}")

        # Wait for a longer time after each batch to avoid being rate-limited
        print(f"Waiting for {DELAY_BETWEEN_BATCHES} seconds after batch {batch_number}...")
        await asyncio.sleep(DELAY_BETWEEN_BATCHES)

    finally:
    # Ensure the browser is closed
        if browser is not None:
            try:
                await browser.close()
            except Exception as e:
                print(f"Error while closing browser: {e}")
        # Run garbage collection to release resources
        gc.collect()
        print(f"Completed batch {batch_number}.")

def main(input_csv: str, output_folder: str):
    """Main function to read CSV, batch process tweets, and save results."""
    # Read input CSV file
    df = pd.read_csv(input_csv)
    df['id_str'] = df['id_str'].astype(str)
    df['URL'] = df.apply(lambda x: f"https://twitter.com/{x['screen_name']}/status/{x['id_str']}", axis=1)

    # Create batches of URLs
    tweet_urls = df['URL'].tolist()
    batches = [tweet_urls[i:i + BATCH_SIZE] for i in range(0, len(tweet_urls), BATCH_SIZE)]

    # Process each batch synchronously
    for batch_number, batch_urls in enumerate(batches, start=1):
        start_time = time.time()
        print(f"Processing batch {batch_number} with {len(batch_urls)} URLs")
        retry_count = 0

        while retry_count <= MAX_BATCH_RESTARTS:
            try:
                # Run the batch in its own event loop
                asyncio.run(scrape_tweets_in_batch(batch_urls, batch_number, output_folder))
                break  # Break out of retry loop if successful
            except BatchRetryException:
                retry_count += 1
                if retry_count > MAX_BATCH_RESTARTS:
                    print(f"Max retries reached for batch {batch_number}. Skipping batch.")
                    break
                else:
                    print(f"Retrying batch {batch_number}. Attempt {retry_count}/{MAX_BATCH_RESTARTS}")
                    # Wait before retrying
                    time.sleep(120)
            except Exception as e:
                print(f"An error occurred while processing batch {batch_number}: {e}")
                # Optionally, you can decide to retry or skip the batch
                break  # Skip the batch after an unexpected error

        end_time = time.time()
        elapsed_time = end_time - start_time
        minutes, seconds = divmod(elapsed_time, 60)
        print(f"Batch {batch_number} completed in {int(minutes)} minutes and {int(seconds)} seconds")

        # Wait for a specified time before starting the next batch
        if batch_number % PAUSE_AFTER_BATCHES == 0:
            # After every PAUSE_AFTER_BATCHES batches, wait for PAUSE_DURATION seconds
            print(f"Completed {PAUSE_AFTER_BATCHES} batches. Waiting for {PAUSE_DURATION} seconds before starting the next batch...")
            time.sleep(PAUSE_DURATION)
        else:
            print(f"Waiting for {DELAY_BETWEEN_BATCHES} seconds before starting the next batch...")
            time.sleep(DELAY_BETWEEN_BATCHES)

if __name__ == "__main__":
    # Define input and output paths
    input_csv_file = "data/csv_file/twitter_data_1.csv"  # Replace with your CSV file path
    output_directory = "parsed_data"  # Directory to save results

    # Ensure the output directory exists
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    # Run the main function
    main(input_csv_file, output_directory)