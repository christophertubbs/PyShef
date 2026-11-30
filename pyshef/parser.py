from dataclasses import dataclass
import re
from typing import Iterable, List, Optional, Tuple

import pandas

_CONTROL_PREFIX = "D"
"""
Control-token prefix used for non-measurement SHEF directives.

:value: The prefix character that identifies control codes.
"""
_MESSAGE_FORMAT_PATTERN = re.compile(r"^\.(A|B|E)[A-Z0-9]*\b")
"""
Pattern that matches SHEF message format markers.

:value: Compiled expression matching `.A`, `.B`, `.E`, and suffixed variants.
"""
_PARAMETER_TOKEN_PATTERN = re.compile(r"^([A-Z][A-Z0-9]{1,7})(?:\s+(.+))?$")
"""
Pattern that extracts a SHEF parameter code and optional inline value.

:value: Compiled expression capturing the parameter code and optional value.
"""
_EXTENDED_E_HEADER_PATTERN = re.compile(r"^\.ER\b", re.IGNORECASE)
"""
Pattern that identifies extended `.ER` message headers.

:value: Compiled case-insensitive expression matching `.ER` line starts.
"""
_EXTENDED_E_CONTINUATION_PATTERN = re.compile(r"^\.E(\d+)\b", re.IGNORECASE)
"""
Pattern that identifies numbered `.E` continuation lines.

:value: Compiled case-insensitive expression matching `.E1`, `.E2`, and similar tokens.
"""
_TIMEZONE_TOKEN_PATTERN = re.compile(r"^[A-Z]{1,3}$")
"""
Pattern that validates SHEF timezone tokens.

:value: Compiled expression for one-to-three uppercase-letter timezone codes.
"""


@dataclass
class _Measurement:
    """
    Represent one parsed SHEF data value.

    :param format: Message format code such as `A`, `B`, or `E`.
    :param station: Station identifier, or ``None`` when the token is unavailable.
    :param date_token: Date token from the record header, or ``None`` when absent.
    :param timezone: Timezone token from the record header, or ``None`` when absent.
    :param parameter: Parsed SHEF parameter code for the measurement.
    :param value: Parsed value token, or ``None`` when a value is not present.
    :param sequence: Zero-based position for sequential `.E` values, or ``None`` for non-sequential rows.
    """

    format: str
    station: Optional[str]
    date_token: Optional[str]
    timezone: Optional[str]
    parameter: str
    value: Optional[str]
    sequence: Optional[int] = None


def _split_slash_tokens(text: str) -> List[str]:
    """
    Split slash-delimited SHEF content into tokens.

    :param text: SHEF content containing slash-delimited fields.
    :returns: Tokens in input order, with surrounding whitespace stripped and
        empty or whitespace-only fields omitted.
    """

    return [token.strip() for token in text.split("/") if token.strip()]


def _extract_parameter_and_value(token: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract a parameter code and optional value from one SHEF token.

    :param token: One slash-delimited SHEF token to parse.
    :returns: A tuple of ``(parameter_code, value)``. The parameter code is
        ``None`` when the token does not match the expected code pattern. The
        value is stripped when present, ``None`` for code-only tokens, or the
        original token text when no parameter code pattern matches.
    """

    token_match = _PARAMETER_TOKEN_PATTERN.match(token)
    if not token_match:
        return None, token
    parameter_code = token_match.group(1)
    raw_value = token_match.group(2)
    stripped_value = raw_value.strip() if raw_value is not None else None
    return parameter_code, stripped_value


def _extract_timezone(parts: List[str], starting_index: int) -> Tuple[Optional[str], int]:
    """
    Extract a timezone token from parsed header parts.

    :param parts: Header tokens split on whitespace.
    :param starting_index: Index where timezone detection should begin.
    :returns: A tuple of ``(timezone_token, next_index)`` where
        ``timezone_token`` is ``None`` when no valid timezone token is found.
        The ``next_index`` is advanced only when a timezone token is consumed.
    """

    if len(parts) > starting_index and _TIMEZONE_TOKEN_PATTERN.fullmatch(parts[starting_index]):
        return parts[starting_index], starting_index + 1
    return None, starting_index


def _parse_dot_a_or_e(line: str, message_format: str) -> List[_Measurement]:
    """
    Parse a single `.A` or `.E` line into measurement rows.

    :param line: Full SHEF line beginning with `.A` or `.E`.
    :param message_format: Format marker used for output rows, usually ``A`` or ``E``.
    :returns: Parsed measurements in input order. `.A` rows have ``sequence``
        set to ``None``. `.E` rows use zero-based sequence values and support
        value-only tokens that inherit the current parameter.
    """
    _, _, payload = line.partition(" ")
    parts = payload.strip().split()
    station = parts[0] if parts else None
    date_token = parts[1] if len(parts) > 1 else None
    data_start = 2
    timezone, data_start = _extract_timezone(parts, data_start)
    data = " ".join(parts[data_start:])
    tokens = _split_slash_tokens(data)

    measurements: List[_Measurement] = []
    current_parameter: Optional[str] = None
    sequence_index = 0
    for token in tokens:
        parameter_code, parsed_value = _extract_parameter_and_value(token)
        if parameter_code and parameter_code.startswith(_CONTROL_PREFIX):
            continue
        if parameter_code and parsed_value is None:
            current_parameter = parameter_code
            continue
        if parameter_code and parsed_value is not None:
            current_parameter = parameter_code
            measurements.append(
                _Measurement(
                    format=message_format,
                    station=station,
                    date_token=date_token,
                    timezone=timezone,
                    parameter=parameter_code,
                    value=parsed_value,
                    sequence=sequence_index if message_format == "E" else None,
                )
            )
            if message_format == "E":
                sequence_index += 1
            continue
        if current_parameter:
            measurements.append(
                _Measurement(
                    format=message_format,
                    station=station,
                    date_token=date_token,
                    timezone=timezone,
                    parameter=current_parameter,
                    value=parsed_value,
                    sequence=sequence_index if message_format == "E" else None,
                )
            )
            if message_format == "E":
                sequence_index += 1
    return measurements


def _parse_dot_er_block(lines: List[str], start_index: int) -> Tuple[List[_Measurement], int]:
    """
    Parse an `.ER` header with numbered `.E` continuation lines.

    :param lines: Normalized non-empty SHEF lines being parsed.
    :param start_index: Index of the `.ER` header line in ``lines``.
    :returns: A tuple of ``(measurements, next_line_index)`` where
        ``measurements`` contains sequential `.E` rows from continuation lines
        and ``next_line_index`` is the first unconsumed line after the block.
        If the `.ER` header has no non-control parameter token, continuation
        values are skipped and an empty measurement list is returned.
    """
    header = lines[start_index]
    _, _, payload = header.partition(" ")
    parts = payload.strip().split()
    station = parts[0] if parts else None
    date_token = parts[1] if len(parts) > 1 else None
    data_start = 2
    timezone, data_start = _extract_timezone(parts, data_start)
    header_tokens = _split_slash_tokens(" ".join(parts[data_start:])) if len(parts) > data_start else []

    parameter: Optional[str] = None
    for token in header_tokens:
        parameter_code, parameter_value = _extract_parameter_and_value(token)
        if parameter_value is not None:
            continue
        if parameter_code and not parameter_code.startswith(_CONTROL_PREFIX):
            parameter = parameter_code
            break

    measurements: List[_Measurement] = []
    line_index = start_index + 1
    sequence_index = 0
    # This loop advances by an index because continuation lines end when the
    # first non-.E<number> line appears, so the caller needs the stopping index.
    while line_index < len(lines):
        line = lines[line_index]
        continuation_match = _EXTENDED_E_CONTINUATION_PATTERN.match(line)
        if continuation_match is None:
            break
        payload = line[continuation_match.end():].strip()
        values = _split_slash_tokens(payload)
        if parameter:
            for value in values:
                measurements.append(
                    _Measurement(
                        format="E",
                        station=station,
                        date_token=date_token,
                        timezone=timezone,
                        parameter=parameter,
                        value=value,
                        sequence=sequence_index,
                    )
                )
                sequence_index += 1
        line_index += 1
    return measurements, line_index


def _parse_dot_b(lines: List[str], start_index: int) -> Tuple[List[_Measurement], int]:
    """
    Parse a `.B` block from its header through `.END`.

    :param lines: Normalized non-empty SHEF lines being parsed.
    :param start_index: Index of the `.B` header line in ``lines``.
    :returns: A tuple of ``(measurements, next_line_index)`` where
        ``measurements`` contains parsed body-row values and
        ``next_line_index`` points to the first line after `.END` or end of
        input. Header parameters are used positionally unless a body token
        provides an explicit ``CODE value`` pair.
    """
    header = lines[start_index]
    _, _, payload = header.partition(" ")
    main, _, tail = payload.partition("/")
    parts = main.strip().split()
    date_token = parts[1] if len(parts) > 1 else None
    timezone, _ = _extract_timezone(parts, 2)
    header_tokens = _split_slash_tokens(tail)
    parameters = [token for token in header_tokens if not token.startswith(_CONTROL_PREFIX)]

    measurements: List[_Measurement] = []
    line_index = start_index + 1
    # This loop advances by an index so the parser can stop exactly at `.END`
    # and return the next unread line for the outer dispatcher.
    while line_index < len(lines):
        line = lines[line_index].strip()
        if not line or line.startswith(":"):
            line_index += 1
            continue
        if line.upper().startswith(".END"):
            return measurements, line_index + 1
        station, _, values_part = line.partition(" ")
        values = _split_slash_tokens(values_part)
        if not values:
            line_index += 1
            continue
        explicit_rows = 0
        for token in values:
            parameter_code, parsed_value = _extract_parameter_and_value(token)
            if parameter_code and parsed_value is not None and not parameter_code.startswith(_CONTROL_PREFIX):
                measurements.append(
                    _Measurement(
                        format="B",
                        station=station,
                        date_token=date_token,
                        timezone=timezone,
                        parameter=parameter_code,
                        value=parsed_value,
                    )
                )
                explicit_rows += 1
        if explicit_rows == 0 and parameters:
            for parameter_index, value in enumerate(values):
                if parameter_index >= len(parameters):
                    break
                measurements.append(
                    _Measurement(
                        format="B",
                        station=station,
                        date_token=date_token,
                        timezone=timezone,
                        parameter=parameters[parameter_index],
                        value=value,
                    )
                )
        line_index += 1
    return measurements, line_index


def parse_shef_lines(lines: Iterable[str]) -> pandas.DataFrame:
    """
    Parse SHEF lines into a pandas DataFrame.

    :param lines: Iterable of raw SHEF lines that may contain `.A`, `.B`,
        `.E`, and non-record preamble content.
    :returns: A dataframe with columns ``format``, ``station``,
        ``date_token``, ``timezone``, ``parameter``, ``value``, and
        ``sequence``. Rows preserve the parsing order, and non-record lines are
        ignored.
    """
    rows: List[_Measurement] = []
    normalized = [line.strip() for line in lines if line.strip()]

    line_index = 0
    # This loop uses an index because `.B` and `.ER` handlers consume a
    # variable number of lines and must return the next unread position.
    while line_index < len(normalized):
        line = normalized[line_index]
        if line.startswith(":"):
            line_index += 1
            continue
        format_match = _MESSAGE_FORMAT_PATTERN.match(line.upper())
        if not format_match:
            line_index += 1
            continue
        message_format = format_match.group(1)
        if message_format == "A":
            rows.extend(_parse_dot_a_or_e(line, "A"))
            line_index += 1
        elif message_format == "E":
            if _EXTENDED_E_HEADER_PATTERN.match(line):
                extended_rows, next_line_index = _parse_dot_er_block(normalized, line_index)
                rows.extend(extended_rows)
                line_index = next_line_index
            else:
                rows.extend(_parse_dot_a_or_e(line, "E"))
                line_index += 1
        else:
            block_rows, next_line_index = _parse_dot_b(normalized, line_index)
            rows.extend(block_rows)
            line_index = next_line_index

    parsed_dataframe = pandas.DataFrame(
        {
            "format": [measurement.format for measurement in rows],
            "station": [measurement.station for measurement in rows],
            "date_token": [measurement.date_token for measurement in rows],
            "timezone": [measurement.timezone for measurement in rows],
            "parameter": [measurement.parameter for measurement in rows],
            "value": [measurement.value for measurement in rows],
            "sequence": [measurement.sequence for measurement in rows],
        }
    )
    return parsed_dataframe


def parse_shef(text: str) -> pandas.DataFrame:
    """
    Parse a SHEF text blob into a pandas DataFrame.

    :param text: Multi-line SHEF content containing one or more records.
    :returns: Parsed dataframe in the same schema and ordering produced by
        :func:`parse_shef_lines`.
    """
    return parse_shef_lines(text.splitlines())
