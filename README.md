# Retention Lens

Two Jupyter notebooks turn the UCI Online Retail II workbook into customer forecasts and a local Power BI report.

| Run in order | What happens |
| --- | --- |
| [01_clean_data.ipynb](01_clean_data.ipynb) | Read both Excel sheets with pandas, remove duplicate lines, separate purchases and credits, audit totals and build order and customer tables. |
| [02_model_and_publish.ipynb](02_model_and_publish.ipynb) | Build time-based customer features, train the two models, evaluate a later 180-day window, segment customers and publish the results to MySQL. |
| [Retention Lens.pbip](powerbi/Retention%20Lens.pbip) | Open the four-page report in Power BI Desktop and refresh its MySQL Import connection. |

## Run on Windows

From the repository folder in PowerShell, use Python 3.12.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m jupyterlab
~~~

Open Notebook 1 and run all cells, then open Notebook 2 using the same kernel. You can stop before its final cell until MySQL is ready. The first run downloads [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) if the workbook is missing. Generated CSVs and fitted model files stay in the local data and artifacts folders.

## How the models work

Each customer snapshot uses purchases before its cutoff. Logistic regression estimates the chance of another purchase in the next 180 days. A conditional linear regression estimates spending among buyers, with validation-based model selection and retransformation correction for the log target. Their product is expected gross revenue in GBP over those 180 days. The notebook compares held-out results with prior 180-day spending, a direct regression and the training mean. K-Means groups customers by purchase recency, frequency and spend.

## Connect MySQL and Power BI

Create a dedicated MySQL 8 database named retention_lens and give the publishing user table creation, read, write, rename and drop permissions in that database. The publication stages a full refresh before switching the tables. Use this database only for project outputs.

Set MYSQL_HOST, MYSQL_PORT, MYSQL_DATABASE and MYSQL_USER in the shell before starting Jupyter if needed. Defaults are 127.0.0.1, port 3306 and retention_lens. The notebook prompts privately for the password. For Power BI Desktop install the MySQL Connector/NET provider, open the PBIP file, set MySqlServer and MySqlDatabase under Transform data → Edit parameters, then refresh and enter your local database credentials in Desktop. The report includes sales overview, customer opportunity, retention and model validation. Its companion folders contain Power BI report and model definitions.

The database holds cleaned purchase and credit lines, orders, customers, a calendar, sales and retention summaries, training and validation snapshots, test predictions with observed outcomes, latest customer predictions, segment summaries, model performance, baselines and the cleaning audit. The Python functions in src support the notebooks. Run the automated checks after generating the outputs.

~~~powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
~~~
