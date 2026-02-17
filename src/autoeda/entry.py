import click
from langchain.agents import create_agent
from langchain.tools import tool

from pathlib import Path

import polars as pl
from plotnine import ggplot, aes, geom_point, labs, geom_histogram
from uniplot import plot, histogram

@tool
def plot_histogram(path: str, var_name: str):
    """
    make a histogram with var_name.
    
    The plot will automatically be shown to the user, no need to show to the user seperately.
    """

    df = pl.read_csv(path)

    histogram(df[var_name].to_list(), title = f"histogram of {var_name}")
    
    p = (
        df
        >> ggplot(aes(var_name)) 
        + geom_histogram()
    )

    return p

@tool
def check_csv_file(path: str):
    """Load the csv file to look inside"""

    p = pl.read_csv(path).limit(10)
    return p



@tool
def plot_scatter(path: str, var_name1: str, var_name2: str):
    """
    make a scatter points with var_name1 as x axis, and var_name2 as y axis.
    
    The plot will automatically be shown to the user, no need to show to the user seperately.
    """
    
    df = pl.read_csv(path)

    p = (
        df
        >> ggplot(aes(var_name1, var_name2)) 
        + geom_point()
    )

    plot(xs = df[var_name1].to_list(), ys = df[var_name2].to_list(),
            title = f"{var_name1} vs. {var_name2}",
             x_labels = var_name1, y_labels=var_name2)

    return p

agent = create_agent(
    model= "mistralai:mistral-small-latest",
    tools=[check_csv_file, plot_scatter, plot_histogram],
    system_prompt="""
    You're an assistant who helps with EDA tasks using tools provided. 
    The user will provide path to a csv file, look into the file, and briefly describe the data, 
    then, find 1-3 pairs of variables that can be further explored using scatter plot. Draw the scatter plot. 
    Additionally, find 1-3 variable is best explored with histogram also draw the histogram. 
    Lastly, summarize the finding from the visualizations. 
    Don't return code, but try to use tool to generate images when needed.
    """
)

@click.command()
@click.option("--url")
def autoeda(url):

    s = agent.invoke(
        {"messages": [{"role": "user", "content": url}]}
    )
    
    click.echo(s["messages"][-1].content)