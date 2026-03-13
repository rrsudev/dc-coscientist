"""
This file contains the functions to extract the final answer, cheatsheet and solution evaluation from model responses.

The functions are:
* extract_answer(response: str) -> str: Extracts the final answer from the model response.
* extract_cheatsheet(response: str, old_cheatsheet: str) -> str: Extracts the cheatsheet from the model response.
* extract_solution(response: str, header: str = "SOLUTION EVALUATION:", error_message : str = "No solution evaluation found") -> str: Extracts the solution evaluation from the model response.

Additional functions can be added as needed.
"""

def extract_answer(
    response: str,
) -> str:
    """
    Extracts the final answer from the model response.

    Looks for <ANSWER>...</ANSWER> tag first; falls back to legacy <answer> or FINAL ANSWER.

    Arguments:
        response : str : The response from the model.

    Returns:
        str : The extracted final answer (if not found, returns "No final answer found").
    """
    import re
    # <ANSWER>...</ANSWER> (canonical format)
    if "<ANSWER>" in response and "</ANSWER>" in response:
        try:
            m = re.search(r"<ANSWER>\s*(.*?)\s*</ANSWER>", response, re.DOTALL | re.IGNORECASE)
            if m and m.group(1).strip():
                return m.group(1).strip()
        except Exception:
            pass
    # Legacy: <answer>...</answer>
    if "<answer>" in response and "</answer>" in response:
        try:
            txt = response.split("<answer>")[-1].strip()
            txt = txt.split("</answer>")[0].strip()
            if txt:
                return txt
        except Exception:
            pass
    # Legacy: FINAL ANSWER: ...
    if "FINAL ANSWER" in response:
        try:
            rest = response.split("FINAL ANSWER")[-1].strip()
            if rest and rest[0] == ":":
                rest = rest[1:].strip()
            idx_1 = rest.find("'''")
            idx_2 = rest.find("```")
            if idx_1 != -1 or idx_2 != -1:
                if idx_1 == -1:
                    rest = rest.split("```")[1].strip()
                elif idx_2 == -1:
                    rest = rest.split("'''")[1].strip()
                else:
                    rest = rest.split("'''" if idx_1 < idx_2 else "```")[1].strip()
            if rest and rest.split("\n")[0].strip().lower() == "python":
                rest = "\n".join(rest.split("\n")[1:]).strip()
            if rest:
                return rest
        except Exception:
            pass
    return "No final answer found"


def extract_cheatsheet(
    response: str,
    old_cheatsheet: str,
) -> str:
    """
    Extracts the cheatsheet from the model response.
    
    Arguments:
        response : str : The response from the model.
        old_cheatsheet : str : The old cheatsheet to return if the new one is not found.

    Returns:
        str : The extracted cheatsheet (if not found, returns the old cheatsheet).
    """
    response = response.strip()
    # <cheatsheet> (content) </cheatsheet>
    if "<cheatsheet>" in response:
        try:
            txt = response.split("<cheatsheet>")[1].strip()
            txt = txt.split("</cheatsheet>")[0].strip()
            return txt
        except:
            return old_cheatsheet
    else:
        return old_cheatsheet


def extract_solution(
    response: str,
    header: str = "SOLUTION EVALUATION:",
    error_message : str = "No solution evaluation found",
) -> str:
    """
    Extracts the solution evaluation from the model response.

    Arguments:
        response : str : The response from the model.
        header : str : The header to search for the solution evaluation.
        error_message : str : The error message to return if the solution evaluation is not found.

    Returns:
        str : The extracted solution evaluation (if not found, returns the error message).
    """
    response = response.strip()
    try:
        txt = response.split(header)[1]
        try:
            txt = txt.split("'''")[1].strip()
        except:
            return txt.strip()
    except:
        return response
        # return error_message
    return txt
